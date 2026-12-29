# SMS spam detection

Classifies English text messages as spam or ham (normal). It trains five scikit-learn models on the
UCI SMS Spam Collection, picks one by cross-validation, and offers it through a command line and a
small Streamlit app.

**[Try it in the browser](https://sms-spam-catch.streamlit.app/)**. If the app is asleep, press the button to wake it.

Blocking a real message is worse than letting one spam message through, so the goal is to catch as much
spam as possible while flagging at most 0.5% of ham.

The repository began as a university NLP assessment on text preprocessing and a bigram language model.
That part was submitted and removed; it is still in the Git history (`git show ab9429a --stat`).

## Run it

Needs Python 3.12 or newer (checked on 3.12, Windows 11) and about 3 minutes for training.

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux and macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-deps

python -m spamdetect.data          # download the dataset, check its SHA-256, split it
python -m spamdetect.train         # choose, train and save the model
```

Then, from the same folder:

```bash
python -m spamdetect.predict "Free prize! Call 09061701461 now"
python -m spamdetect.predict --file messages.csv     # needs a header row with a "text" column
streamlit run app/streamlit_app.py
python -m spamdetect.compare       # Bag of Words against TF-IDF
pytest
ruff check .
```

`predict` prints one JSON object per message. Rows it cannot score, such as empty ones, get an `error`
field and the command ends with exit code 1. The trained model is included in
`models/`, so `predict` and the app work without training. Training replaces it and writes `reports/`
(metrics, plots and the misclassified test messages), which Git ignores.

## Data

[SMS Spam Collection v.1](https://doi.org/10.24432/C5CC84), Almeida and Gómez Hidalgo, 2011, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is downloaded when needed and not stored here.

The file has 5,574 messages. Removing 414 exact copies leaves 5,160: 4,518 ham and 642 spam (12.4%).

## Method

1. **Preprocessing.** Text is lowercased, and links, emails, phone numbers, prices and numbers become
   tokens such as `phonetoken`. The function runs inside the saved pipeline, so training and prediction
   cannot differ.
2. **Masked values.** The dataset's authors hid private numbers in ham as `&lt;#&gt;`. This mark appears
   254 times in ham and never in spam, so it is converted to an ordinary number token. Otherwise the
   model would use it as a giveaway that real messages never contain.
3. **Split.** 80% training, 20% test, with the same share of spam in both and a fixed seed. Spam campaigns
   repeat one text with another phone number, so messages with a cosine similarity of 0.8 or more form a
   group, and a group is never divided between training and test or between cross-validation folds.
4. **Features.** TF-IDF of words and word pairs, plus groups of 2 to 5 letters. `features.method` in
   `config.yaml` can switch to `binary` or `count`.
5. **Choice of model.** Five-fold cross-validation on the training part only. Class weights handle the
   imbalance for the linear models and the forest. The decision threshold is also set there, as the one
   with the highest spam recall while ham false positives stay within 0.5%. If models are within
   0.5 points of recall, the simpler one wins.
6. **Test.** The test part is scored with the chosen model and threshold, and affects neither.

## Results

Selected: logistic regression (`C=30`), threshold 0.356.

| Test set, 1,032 messages | Accuracy | Precision | Recall | F1 | Ham flagged | Spam missed |
| --- | --- | --- | --- | --- | --- | --- |
| **Selected model** | 0.993 | 1.000 | 0.945 | 0.972 | 0 of 904 | 7 of 128 |
| Naive Bayes baseline, threshold from cross-validation | 0.978 | 0.973 | 0.844 | 0.904 | 3 of 904 | 20 of 128 |
| Naive Bayes baseline, threshold 0.5 | 0.961 | 1.000 | 0.688 | 0.815 | 0 of 904 | 40 of 128 |
| Always answer ham | 0.876 | – | 0 | – | 0 of 904 | 128 of 128 |

With 128 spam messages the test recall is uncertain: its 95% interval is 0.891 to 0.973. Zero flagged ham
is partly luck, since cross-validation gave 0.47%.

| Cross-validation on training data | Precision | Recall | F1 | PR-AUC | Ham flagged |
| --- | --- | --- | --- | --- | --- |
| **Logistic regression** | 0.967 | 0.953 | 0.960 | 0.986 | 0.47% |
| Linear SVM | 0.965 | 0.951 | 0.958 | 0.986 | 0.50% |
| Multinomial Naive Bayes | 0.972 | 0.932 | 0.951 | 0.978 | 0.39% |
| Complement Naive Bayes | 0.972 | 0.932 | 0.951 | 0.978 | 0.39% |
| Random forest | 0.963 | 0.913 | 0.937 | 0.974 | 0.50% |

Removing stop words, stemming, dropping letter groups and adding message statistics did not improve recall.

### Change from the first version

The first version reported test recall 0.977 and F1 0.973 with a linear SVM. Its split was random, and 60 of
its 128 test spam messages had a near-copy (similarity 0.8 or more) in the training data. The current numbers
come from a different test set without that overlap, so they are a fairer estimate and not a like-for-like drop.

### What it misses

The seven missed spam messages mostly lack the usual signs. Some read like chat ("Hello darling how are you
today?..."), one is a joke headline and one is a cut-off account notice.

### Bag of Words and TF-IDF

Words and word pairs only, default model settings, threshold 0.5, same test set:

| Features | Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Bag of Words | Naive Bayes | 0.990 | 0.976 | 0.945 | 0.960 |
| Bag of Words | Linear SVM | 0.986 | 0.983 | 0.898 | 0.939 |
| TF-IDF | Naive Bayes | 0.935 | 1.000 | 0.477 | 0.646 |
| TF-IDF | Linear SVM | 0.990 | 0.954 | 0.969 | 0.961 |

TF-IDF is not better everywhere. With Naive Bayes at threshold 0.5 it reaches 93.5% accuracy while missing
more than half of the spam. This table is for comparison and does not influence the selected model.

## Limits

- The messages are from 2011 or earlier, mostly from the UK and Singapore. Newer scams and other languages
  are not covered.
- Real messages with a phone number and an instruction, such as bank codes, can be marked as spam. The app
  has an example.
- The spam score is not a calibrated probability.
- Model settings and the threshold are chosen on the same folds, so the cross-validation figures are
  slightly optimistic.
- Messages over 1,000 characters are refused.

## Structure

```text
config.yaml               settings: split, features, grids, limits
src/spamdetect/
  data.py                 download, parse, remove copies, group, split
  preprocessing.py        text cleaning
  features.py             binary, count and TF-IDF features
  models.py               the five models and their grids
  train.py                selection, threshold, final test, saved files
  evaluate.py             metrics, threshold rule, plots, error table
  compare.py              Bag of Words against TF-IDF
  predict.py              saved-model loading, command line, explanation
app/streamlit_app.py      web page over predict.py
models/                   the trained model and its metadata
notebooks/01_eda.ipynb    first look at the data
tests/                    run on made-up messages, without the dataset
```

## Credits

Written by Mostafa Mohamed Rashwan. Some commits were made with Claude, as the Git history shows.
The dataset and the projects that inspired the design are credited in [NOTICE.md](NOTICE.md).
The code is under the [MIT licence](LICENSE).
