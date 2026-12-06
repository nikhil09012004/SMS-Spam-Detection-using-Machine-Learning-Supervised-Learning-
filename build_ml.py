"""Bundle NLTK resources before Vercel starts the read-only function."""

from pathlib import Path
import shutil
import nltk

data_dir = Path(__file__).resolve().parent / "nltk_data"
for resource, resource_path in (
    ("punkt_tab", "tokenizers/punkt_tab/english"),
    ("stopwords", "corpora/stopwords"),
):
    try:
        installed = Path(str(nltk.data.find(resource_path)))
    except LookupError:
        nltk.download(resource, download_dir=str(data_dir), raise_on_error=True)
    else:
        destination = data_dir / resource_path
        if installed.resolve() != destination.resolve():
            shutil.copytree(installed, destination, dirs_exist_ok=True)

# Verify the packaged entry point, model, and tokenizer during the build.
from wsgi import app

with app.test_client() as client:
    response = client.post("/predict", json={
        "message": "Are we meeting for coffee tomorrow?",
        "check_urls": False,
    })
    if response.status_code != 200 or not response.json.get("success"):
        raise RuntimeError("ML deployment smoke test failed")
