Put NEW TRAINING images in the exact class subfolders prepared by setup_folders.py.
Example: Apple 10/item01__front.jpg and Apple 10/item01__back.jpg.
Use the SAME specimen/session prefix before __ for related views, across all batches.
Files without __ are grouped together conservatively within their class.
Never place official Test or phone holdout images here. Do not copy holdout photos
with changed filenames: byte and visual overlap checks reject this.
The dashboard Retrain button uses fixed selected hyperparameters, creates a backup,
and reports a separate updated grouped validation score and monitoring metrics.
