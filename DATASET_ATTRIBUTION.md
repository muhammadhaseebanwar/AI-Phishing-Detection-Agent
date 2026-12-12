# Dataset Attribution

## PhiUSIIL Phishing URL Dataset

- Dataset: PhiUSIIL Phishing URL Dataset
- Repository: UCI Machine Learning Repository
- Dataset ID: 967
- Creators: Arvind Prasad and Shalini Chandra
- DOI: 10.1016/j.cose.2023.103545
- Dataset licence: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Licence: https://creativecommons.org/licenses/by/4.0/

## Modifications

This project uses a derived copy of the PhiUSIIL Phishing URL Dataset. Modifications include:

- Retaining the URL and target label fields.
- Removing missing records and duplicate URLs.
- Filtering valid target labels.
- Converting labels for model training.
- Creating deterministic stratified train/test splits.
- Extracting structural URL features.
- Training and evaluating derived URL detection models.

When redistributing the dataset derivatives or trained URL model, retain this attribution and indicate that the model and processed data are derived from the PhiUSIIL dataset.
