"""
translator.py - The inference engine for my English to French translator.

I kept this separate from app.py so that the Flask file only worries about
handling web requests, while everything model related lives here. It also means
I can test the translation logic on its own without starting a web server.

The tricky part of deploying a seq2seq model is that the model I trained cant be
used directly for translation. During training I used teacher forcing, meaning
the decoder was handed the correct French word at every step. At translation time
I dont have the French sentence (thats the whole point), so I have to rebuild the
encoder and decoder as two separate models and generate the output word by word.
"""

import os
import json
import pickle

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Where the saved artifacts live
# I build the path relative to this file instead of hardcoding it, so the app
# works the same whether I run it locally or inside the Docker container
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")


class Translator:
    """
    Loads the trained seq2seq model and translates English sentences to French.

    I wrapped this in a class so that all the loading happens exactly once when
    the app starts up, instead of on every single request. Loading the model
    takes a few seconds, so doing it per request would make the site painfully
    slow for the user.
    """

    def __init__(self, model_dir=MODEL_DIR):
        # Loading the config values I saved during training
        # These have to match training exactly, if the padding length is wrong
        # the model gets a differently shaped input and the output is garbage
        with open(os.path.join(model_dir, "config.json"), "r") as f:
            config = json.load(f)

        self.en_max_len = config["en_max_len"]      # 15, the English padding length
        self.fr_max_len = config["fr_max_len"]      # 23, the French padding length
        self.lstm_units = config["lstm_units"]      # 256, needed to shape the state inputs

        # Loading the two tokenizers
        # These hold the word to index mappings built during training. Without them
        # I have no way to turn user text into the integers the model understands,
        # or to turn the predicted integers back into readable French
        with open(os.path.join(model_dir, "en_tokenizer.pkl"), "rb") as f:
            self.en_tokenizer = pickle.load(f)
        with open(os.path.join(model_dir, "fr_tokenizer.pkl"), "rb") as f:
            self.fr_tokenizer = pickle.load(f)

        # Building a reverse lookup (index back to word) for decoding predictions
        # The model outputs a number like 47 and I need to know that means "chat"
        self.fr_index_to_word = {i: w for w, i in self.fr_tokenizer.word_index.items()}

        # Loading the trained model
        # compile=False because I'm only doing predictions, never training again.
        # It skips rebuilding the optimizer which makes startup faster and avoids
        # a class of loading errors
        self.model = load_model(os.path.join(model_dir, "translator_model.keras"),
                                compile=False)

        # Splitting the trained model into a separate encoder and decoder
        self._build_inference_models()

        # The tokenizer strips angle brackets when it builds the vocabulary, so
        # "<start>" was stored as the plain word "start". I look these up once here
        # rather than every request
        self.start_token = self.fr_tokenizer.word_index["start"]
        self.end_token = self.fr_tokenizer.word_index["end"]

        # Compiling the two models into TensorFlow graphs.
        #
        # This is the single biggest performance fix in the whole app. Calling a
        # Keras model normally goes through a lot of Python: every call re-enters
        # the framework, checks shapes, dispatches layer by layer. That overhead is
        # invisible when you call it once, but greedy decoding calls the decoder
        # once PER OUTPUT WORD, so a 15 word sentence pays it 15 times over.
        #
        # tf.function traces the model once and compiles it down to a single graph
        # that runs in C++ with no Python in the loop. input_signature pins the
        # exact input shapes so it only ever traces once, instead of re-tracing
        # every time it sees a slightly different input.
        #
        # I measured this on my own machine to check it was worth doing. For one
        # sentence: .predict() took about 1500ms, calling the model directly took
        # about 230ms, and the compiled version took about 26ms. The free tier
        # server is far slower than my laptop so the absolute numbers are worse
        # there, but the ratio is what matters and it is a large win.
        self._compiled_encoder = tf.function(
            lambda x: self.encoder_model(x, training=False),
            input_signature=[tf.TensorSpec(shape=(1, self.en_max_len), dtype=tf.int32)],
        )

        self._compiled_decoder = tf.function(
            lambda t, h, c: self.decoder_model([t, h, c], training=False),
            input_signature=[
                tf.TensorSpec(shape=(1, 1), dtype=tf.int32),
                tf.TensorSpec(shape=(1, self.lstm_units), dtype=tf.float32),
                tf.TensorSpec(shape=(1, self.lstm_units), dtype=tf.float32),
            ],
        )

        # Warming the model up with one throwaway translation.
        # The first call is always the slowest because thats when tf.function
        # actually traces and compiles the graph. Doing it here at startup means
        # the cost is paid once while the app is booting, rather than being paid by
        # whoever happens to be the first person to visit the site.
        self.translate("new jersey is sometimes quiet during autumn .")

    def _build_inference_models(self):
        """
        Rebuilds the encoder and decoder as two standalone models.

        This is the same logic I used in the notebook. The key idea is that I pull
        the already trained layers out of the loaded model by name, so both new
        models reuse the exact same weights. Nothing is retrained here, I'm only
        rewiring the existing pieces into a shape thats usable for step by step
        generation.
        """
        # ENCODER: takes an English sentence and returns its final hidden states
        # Those two states are the "summary" of the sentence that gets handed to
        # the decoder as its starting context
        encoder_inputs = self.model.get_layer("encoder_input").output
        _, state_h, state_c = self.model.get_layer("encoder_lstm").output
        self.encoder_model = Model(encoder_inputs, [state_h, state_c])

        # DECODER: takes ONE word plus the previous states, predicts the next word
        # The shape is (1,) instead of the full sentence length because at
        # translation time I feed it a single word per step in a loop
        decoder_state_input_h = Input(shape=(self.lstm_units,), name="decoder_state_h")
        decoder_state_input_c = Input(shape=(self.lstm_units,), name="decoder_state_c")
        decoder_input_single = Input(shape=(1,), name="decoder_input_single")

        # Reusing the trained embedding, LSTM and output layers by name
        decoder_embedding = self.model.get_layer("decoder_embedding")
        decoder_lstm = self.model.get_layer("decoder_lstm")
        decoder_dense = self.model.get_layer("output_layer")

        emb_out = decoder_embedding(decoder_input_single)
        dec_out, out_h, out_c = decoder_lstm(
            emb_out, initial_state=[decoder_state_input_h, decoder_state_input_c]
        )
        decoder_pred = decoder_dense(dec_out)

        # The decoder returns the prediction AND its updated states, because those
        # states have to be fed back in on the next loop iteration to carry context
        self.decoder_model = Model(
            [decoder_input_single, decoder_state_input_h, decoder_state_input_c],
            [decoder_pred, out_h, out_c],
        )

    def check_vocabulary(self, sentence):
        """
        Finds any words the model has never seen before.

        I added this because of what I found during evaluation in the notebook:
        when I fed it "syria" (not in the 227 word training vocabulary) the model
        quietly replaced it with "paris". Thats confusing for a user who has no
        idea why the output is wrong, so instead of hiding it I warn them which
        words fell outside the vocabulary.

        I filter out pure punctuation first. The Keras tokenizer strips punctuation
        when it builds its vocabulary, so tokens like "," and "." are never keys in
        word_index and a naive check would wrongly report them as unknown on every
        single sentence. Punctuation is handled fine by the model, its just not
        stored the way the words are.

        Returns a list of the unknown words (empty list if everything is known).
        """
        known_words = self.en_tokenizer.word_index
        unknown = []

        # Lowercasing because the tokenizer lowercased everything during training
        for token in sentence.lower().split():
            # Stripping punctuation off the edges of the token, so "winter." and
            # "winter" are treated as the same word
            cleaned = token.strip(".,!?;:\"'()")

            # Skipping anything that was only punctuation to begin with
            if not cleaned:
                continue

            if cleaned not in known_words:
                unknown.append(cleaned)

        return unknown

    def translate(self, sentence):
        """
        Translates an English sentence into French, one word at a time.

        The steps are:
        1. Turn the English words into numbers and pad to the training length
        2. Run it through the encoder to get the context states
        3. Start the decoder off with the <start> token
        4. Loop: predict the next word, feed it back in, repeat
        5. Stop at <end> or when we hit the max French length

        This is greedy decoding, at each step I just take the single highest
        probability word. Its simple and fast, which matters for a web app where
        the user is waiting on a response.

        A performance note, because getting this fast enough took real work. My
        first version used .predict() like the notebook did, which was far too slow
        once deployed: .predict() is built for running over large batches and does a
        lot of setup on every call, and greedy decoding calls the decoder once PER
        OUTPUT WORD. A 15 word sentence paid that cost 15 times over and translations
        took more than a minute on the free tier server.

        So this version uses the tf.function compiled graphs built in __init__
        instead. They run the whole forward pass in C++ with no Python in the loop,
        which is the right way to do repeated single sample inference like this.
        """
        # Step 1: tokenize and pad exactly the way I did during training
        seq = self.en_tokenizer.texts_to_sequences([sentence])
        seq = pad_sequences(seq, maxlen=self.en_max_len, padding="post")

        # Step 2: encode the English sentence into the two context states.
        # Converting to a tensor up front with the exact dtype the compiled graph
        # expects, so it uses the trace it already built instead of making a new one
        seq = tf.convert_to_tensor(seq, dtype=tf.int32)
        h, c = self._compiled_encoder(seq)

        # Step 3: the decoder always begins with the <start> token
        target_seq = tf.constant([[self.start_token]], dtype=tf.int32)

        # Step 4: build the French sentence word by word
        translation = []
        for _ in range(self.fr_max_len):
            pred, h, c = self._compiled_decoder(target_seq, h, c)

            # Taking the index with the highest probability (greedy choice).
            # I only pull the single winning index out of the tensor rather than
            # converting the whole vocabulary sized array to numpy, since that
            # conversion happens on every word and adds up over a sentence
            predicted_id = int(tf.argmax(pred[0, 0, :]).numpy())

            # Step 5: <end> means the model thinks the sentence is finished
            if predicted_id == self.end_token:
                break

            word = self.fr_index_to_word.get(predicted_id)
            # Skipping padding (index 0) and anything unmapped, just to be safe
            if word is not None and predicted_id != 0:
                translation.append(word)

            # Feeding the predicted word back in as the next input, along with the
            # updated states. This is what carries the context forward
            target_seq = tf.constant([[predicted_id]], dtype=tf.int32)

        return " ".join(translation)


# Running this file directly gives me a quick way to check the model loads and
# translates properly, without having to spin up Flask first
if __name__ == "__main__":
    print("Loading model...")
    t = Translator()
    print("Model loaded.\n")

    # These are the exact 5 sentences I used in the notebook evaluation.
    # I reuse them here on purpose: if the deployed model produces the same output
    # it did during training, that confirms the model and tokenizers were saved and
    # reloaded correctly. Sentence 4 and 5 are the interesting ones since I already
    # know they fail in specific ways (it mistranslates "small", and "syria" isnt in
    # the vocabulary), so seeing those same failures repeat is actually a good sign
    tests = [
        "france is beautiful during summer , and it is cold in winter .",
        "his favorite fruit is the apple , but my favorite is the orange .",
        "california is never rainy during march , but it is sometimes hot in july .",
        "she saw a small red car .",
        "syria is usually warm during june , and it is cold in january .",
    ]
    for i, s in enumerate(tests, 1):
        unknown = t.check_vocabulary(s)
        print(f"Sentence {i}")
        print(f"  EN: {s}")
        print(f"  FR: {t.translate(s)}")
        # Printing the out of vocabulary words so I can verify the check works
        if unknown:
            print(f"  Unknown words: {unknown}")
        print()