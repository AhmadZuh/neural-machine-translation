# English-to-French Neural Machine Translation

I trained a word-level LSTM to translate short English sentences into French, then built a Flask app and packaged it with Docker. The browser interface includes example sentences, a live word count, and a warning when the input contains words the model has never seen.

![The translator showing an English sentence and the French translation it generated](screenshots/translator-demo.jpg)

## Model and results

The [training notebook](notebooks/translation-training.ipynb) uses 137,860 English–French sentence pairs. Weather descriptions make up 54.0% of the corpus and fruit preferences make up 25.8%, based on a keyword analysis. There are 227 distinct English and 355 distinct French forms before tokenization. After normalization and the addition of special tokens, including padding, the model's vocabulary sizes are 201 and 348.

The encoder and decoder each use a 256-dimensional embedding and a 256-unit LSTM. The encoder turns the English sequence into two state vectors that initialize the French decoder. During training, the decoder receives the correct preceding French token at each step. The model has **1,280,604 parameters**, with sequences padded to 15 English and 23 French tokens.

I trained for 30 epochs, held out 27,572 pairs for testing, and reserved 10% of the training partition for validation.

| Measurement | Token accuracy | Loss |
| --- | ---: | ---: |
| Training at epoch 30 | 99.94% | 0.0019 |
| Validation at epoch 30 | 99.76% | 0.0089 |
| Training partition after fitting | 99.94% | 0.0022 |
| Held-out test set | 99.78% | 0.0086 |

The training and test scores differ by 0.16 percentage points. The metric scores next-token predictions with the reference French context and includes padding. The notebook also shows five examples of the model generating translations on its own.

## Getting inference fast enough for the web

At inference time, the decoder has to feed back its own prediction one token at a time. I built separate encoder and decoder models from the trained Keras layers, then wrapped both calls in `tf.function` with fixed input signatures. The app warms up the graphs with a translation on startup, so the first user request can reuse them.

Calling Keras `.predict()` for every token was slow on the shared hosting CPU. Here is what I measured on my laptop for the same sentence with each approach.

| Inference approach | Approximate time |
| --- | ---: |
| Keras `.predict()` | 1,500 ms |
| Direct Keras calls | 230 ms |
| Compiled TensorFlow graphs | 26 ms |

The Docker image runs Gunicorn with one worker and one thread to keep memory use down. Its 120-second timeout gives TensorFlow and the checkpoint time to load. The dependency markers select the TensorFlow build for Linux x86_64 or aarch64, so the container can run natively on both.

## Run locally

Clone this repository and run the following from its root. The checkpoint, tokenizers and configuration are bundled under [`model/`](model/).

```bash
docker build -t neural-machine-translation .
docker run --rm -p 127.0.0.1:5001:5000 neural-machine-translation
```

Open [localhost:5001](http://localhost:5001) after the model loads. Pick an example or enter your own sentence and select **Translate**.

```bash
curl http://localhost:5001/health
curl http://localhost:5001/translate \
  -H 'Content-Type: application/json' \
  -d '{"sentence":"his favorite fruit is the apple , but my favorite is the orange ."}'
```

On a compatible Linux system with Python 3.11, you can also install `requirements.txt` in a virtual environment and run `python app.py`. The native server defaults to port 5000. Run `python translator.py` to translate the five test sentences from the command line.

To run the training notebook in Colab, put `en.csv` and `fr.csv` from the [ZAKA course data folder](https://github.com/zaka-ai/machine_learning_certification/tree/main/Challenge%207) in the root of the mounted Google Drive. The notebook writes deployment files to `MyDrive/translator_deploy`.

## Where the model struggles

The app accepts up to 15 whitespace-delimited words. The small corpus works best for familiar weather and fruit sentences, and the model can drop part of a French negation or substitute a known word for an unfamiliar one. For example, it translated `syria` as `californie` and flagged `syria` as outside the vocabulary. Decoding is greedy, and the decoder relies on the encoder's final state without an attention mechanism.

Built during the **ZAKA Machine Learning Specialization** using the English–French corpus supplied by ZAKA.
