# mixsub

Subtract an official instrumental, acapella, or stems from a full mix.

## Project Status

mixsub is in early development and is not intended for general use.

## Usage
```
mixsub mix.wav element.wav residual.wav
```

The inputs must be mono 32-bit float WAV files and the same length and sample rate.

## Development

Requires [Git](https://git-scm.com/install/) and [Python 3.15](https://www.python.org/downloads/) or newer.

Clone the repo:
```bash
git clone https://github.com/jlachniet/mixsub
cd mixsub
```

Create and activate a virtual environment on Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Create and activate a virtual environment on macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install and run:
```bash
pip install -e . --group dev
mixsub
```

Lint, format, and test (run before committing):
```bash
ruff check --fix
ruff format
pytest
```

## License

mixsub is licensed under the [GNU General Public License v3.0 or later](LICENSE).
