# COMP309-402-Group4

Data Analytics Group Project, based on Toronto Police Service datasets.

## Installation

Python 3.11 or greater is required. I would recommend avoiding Python 3.15
since it released very recently and C-extension packages may still be upgrading
to 3.15. Not sure about instructions for Anaconda, as you may already have
the necessary packages to run the scripts there.

To install with conventional [Python](https://www.python.org/downloads/):

```sh
        $ python -m venv .venv
        $ source .venv/bin/activate  # Windows: .venv\Scripts\activate
(.venv) $ pip install .
(.venv) $ python main.py
...
```

If you use [uv](https://docs.astral.sh/uv/), simply use `uv run` and it will
automatically create a virtual environment for you:

```sh
uv run main.py
```
