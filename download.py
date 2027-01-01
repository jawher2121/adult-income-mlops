"""Download the public UCI Adult training file and verify its contents."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
DIGEST = "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d"


def fetch():
    path = Path(__file__).with_name("adult.data")
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != DIGEST:
            raise ValueError(
                "Local adult.data differs from the reference file. Move it before retrying."
            )
        return path
    with urlopen(URL, timeout=45) as response:
        data = response.read()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI file. Check the source before training.")
    path.write_bytes(data)
    return path


if __name__ == "__main__":
    print(fetch())
