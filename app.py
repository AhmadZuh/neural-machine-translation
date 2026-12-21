"""
app.py - The Flask web application for my English to French translator.

This is the file that runs the website. I purposefully kept it thin: it handles
web requests and nothing else. All the model logic lives in translator.py, so if
I ever needed to change how translation works I wouldnt have to touch this file
at all.

There are three routes:
  /           serves the web page
  /translate  takes an English sentence and returns the French as JSON
  /health     a simple status check, useful for the hosting platform
"""

import os

from flask import Flask, render_template, request, jsonify

from translator import Translator

app = Flask(__name__)

# Loading the model once when the app starts, not on every request.
# Loading takes a few seconds, so doing it per request would mean every user
# waits several seconds for something that only needs to happen one time.
print("Loading the translation model, this takes a few seconds...")
translator = Translator()
print("Model loaded, the app is ready.")


@app.route("/")
def home():
    """Serves the main page with the input form."""
    return render_template("index.html")


@app.route("/translate", methods=["POST"])
def translate():
    """
    Takes an English sentence and returns the French translation as JSON.

    The frontend calls this with JavaScript so the page doesnt have to reload
    every time, which makes the app feel much more responsive.

    I always return a JSON object with the same shape so the frontend only ever
    has to deal with one format:
      success       whether the translation worked
      translation   the French output
      unknown_words any words the model has never seen
      error         a message to show the user if something went wrong
    """
    # Reading the sentence out of the request body.
    # silent=True stops Flask from throwing if the body isnt valid JSON, so I can
    # return a clean error message instead of a 500 page
    data = request.get_json(silent=True) or {}
    sentence = (data.get("sentence") or "").strip()

    # Guard 1: empty input
    # Without this the model would still run and return a meaningless result
    if not sentence:
        return jsonify({
            "success": False,
            "error": "Please enter an English sentence to translate."
        }), 400

    # Guard 2: length limit
    # The model was trained on sentences padded to 15 words, so anything longer
    # gets silently cut off. I'd rather tell the user whats happening than let
    # them wonder why half their sentence disappeared
    word_count = len(sentence.split())
    if word_count > translator.en_max_len:
        return jsonify({
            "success": False,
            "error": (
                f"That sentence is {word_count} words long. This model was trained "
                f"on sentences of up to {translator.en_max_len} words, so please try "
                "a shorter one."
            )
        }), 400

    # Running the actual translation.
    # I wrap this in a try/except so that an unexpected model error shows the user
    # a readable message instead of crashing the whole page with a 500
    try:
        unknown_words = translator.check_vocabulary(sentence)
        french = translator.translate(sentence)

        return jsonify({
            "success": True,
            "translation": french,
            "unknown_words": unknown_words
        })

    except Exception as e:
        # Logging the real error to the server console for my own debugging,
        # while the user only sees a friendly version of it
        print(f"Translation error: {e}")
        return jsonify({
            "success": False,
            "error": "Something went wrong while translating. Please try again."
        }), 500


@app.route("/health")
def health():
    """
    A simple health check endpoint.

    Hosting platforms use something like this to confirm the app actually started
    up properly. Its also a quick way for me to check the container is alive
    without loading the full page.
    """
    return jsonify({"status": "ok", "model_loaded": translator is not None})


if __name__ == "__main__":
    # Reading the port from an environment variable because hosting platforms
    # assign the port themselves and pass it in this way. Falling back to 5000
    # for when I'm running locally.
    port = int(os.environ.get("PORT", 5000))

    # host="0.0.0.0" is essential inside Docker. The default (127.0.0.1) only
    # accepts connections from inside the container itself, so the site would be
    # unreachable from outside. 
    # debug=False because debug mode exposes an interactive console, which would
    # be a security hole on a public site
    app.run(host="0.0.0.0", port=port, debug=False)