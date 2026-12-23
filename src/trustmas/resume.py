"""Resume interrupted runs: keep finished rows, redo ones Ollama never answered."""
import csv

# The server was unreachable or failed, so the model never got a fair try.
# Timeouts are NOT here: the model had its chance, and that counts as wrong.
RETRY = {"ConnectionError", "ConnectTimeout", "HTTPError", "ChunkedEncodingError"}


def finished_rows(path, keep=lambda row: True) -> list:
    """Rows from an earlier run that don't need to be done again."""
    if not path.exists():
        return []
    with open(path, newline="") as f:
        # a row cut off by a crash has missing (None) fields
        return [r for r in csv.DictReader(f)
                if None not in r.values() and r.get("error", "") not in RETRY and keep(r)]
