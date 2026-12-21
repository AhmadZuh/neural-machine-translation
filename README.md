# English-to-French Neural Machine Translation

A word-level LSTM translation model with a Flask API and browser interface. The project covers training in Keras, exporting a checkpoint and tokenizers, and serving the trained model in a Docker container. The app shows input length and flags words outside the model's vocabulary.

## Model and data

The notebook trains a sequence-to-sequence encoder–decoder on **137,860 English–French sentence pairs**. The encoder and decoder each use a 256-dimensional embedding and a 256-unit LSTM. The decoder starts from the encoder's hidden and cell states and uses teacher forcing during training. The saved model contains **1,280,604 model parameters**.

The course corpus centers on weather (54.0%) and fruit preferences (25.8%), based on the notebook's keyword analysis. The exploration counts 227 distinct English and 355 distinct French whitespace-separated forms. The Keras tokenizers normalize case and filter punctuation, so the model's index sizes are 201 for English and 348 for French, including padding and the applicable special tokens. Prepared sequences are 15 English and 23 French tokens long.

## Recorded results

The [training notebook](notebooks/translation-training.ipynb) uses an 80/20 split with 27,572 held-out pairs, then reserves 10% of the training partition for validation. These are the saved Keras token-level accuracy and loss values from the export that includes the deployment save step.

| Measurement | Accuracy | Loss |
| --- | ---: | ---: |
| Epoch 30 training | 99.94% | 0.0019 |
| Epoch 30 validation | 99.76% | 0.0089 |
| Post-training evaluation on the train partition | 99.94% | 0.0022 |
| Held-out test evaluation | 99.78% | 0.0086 |

The recorded train–test gap is 0.16 percentage points. The Keras metric evaluates teacher-forced next-token predictions and includes padded positions. The notebook records five free-running examples and reports no BLEU or sentence-level accuracy. The earlier notebook export logs 99.95% training and 99.78% validation accuracy at epoch 30, with 99.79% held-out test accuracy. Those values appear in the inherited notebook commentary and the original deployment write-up. The original write-up also lists 1,287,516 parameters. Both notebook model summaries and the shipped checkpoint's layer weights give 1,280,604.

The earlier export substituted `paris` for the out-of-vocabulary word `syria`. The deployment-era notebook and the packaged model both returned `californie` in that example. The app flagged `syria` as unknown.

## Inference and deployment

At startup, the app loads the Keras checkpoint and rebuilds separate inference encoder and decoder models from its trained layers. The decoder greedily feeds back the previous prediction until it generates an end token or reaches the configured cap. Fixed input signatures let TensorFlow trace the encoder and decoder once. The app warms them up with one translation at startup.

The original implementation records these approximate laptop timings for one sentence. Hosted response times depend on hardware and cold starts.

| Inference approach | Recorded time |
| --- | ---: |
| Keras `.predict()` | ~1,500 ms |
| Direct Keras model calls | ~230 ms |
| `tf.function`-compiled encoder and decoder | ~26 ms |

Docker uses Python 3.11 and Gunicorn with one worker, one thread and a 120-second timeout. The unchanged requirements select TensorFlow CPU for Linux x86_64 and TensorFlow for Linux aarch64. The application accepts `POST /translate` with a JSON `sentence` field and exposes `GET /health` for readiness.

## Run locally

With Docker running, clone this repository and run these commands from its root.

```bash
docker build -t neural-machine-translation .
docker run --rm -p 127.0.0.1:5001:5000 neural-machine-translation
```

Open [localhost:5001](http://localhost:5001) after the application reports that the model is ready. Try an example in the browser or call the API.

```bash
curl http://localhost:5001/health
curl http://localhost:5001/translate \
  -H 'Content-Type: application/json' \
  -d '{"sentence":"his favorite fruit is the apple , but my favorite is the orange ."}'
```

For a native run on a compatible Linux system with Python 3.11, use the same pinned requirements.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

The native server defaults to port 5000. Run `python translator.py` in the same environment for the original five-sentence console smoke check. On Apple Silicon, the Linux container uses the aarch64 dependency marker.

The checkpoint, tokenizers and configuration are included in [`model/`](model/), so local inference requires no training data download. To reproduce the original training workflow separately, open the notebook in Google Colab and place `en.csv` and `fr.csv` from the [ZAKA course data folder](https://github.com/zaka-ai/machine_learning_certification/tree/main/Challenge%207) at the root of the Google Drive mounted by the notebook. The final cell exports model files to `MyDrive/translator_deploy`.

## Limitations

- The app accepts up to 15 whitespace-delimited words. Its small vocabulary and narrow training corpus limit it to short, familiar sentence patterns.
- Unknown words can yield plausible but incorrect substitutions. The vocabulary warning identifies the input words and decoding still returns a prediction.
- The model sometimes drops part of a French negation or mistranslates an unfamiliar modifier. It uses greedy decoding and a single fixed encoder state, with no attention mechanism.
- The original free-tier Render deployment reported cold starts after periods of inactivity. The local app runs from the bundled checkpoint.

Developed during the **ZAKA Machine Learning Specialization**. ZAKA supplied the parallel corpus and the application displays the original ZAKA attribution.
