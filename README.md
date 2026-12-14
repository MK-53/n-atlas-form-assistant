# N-ATLaS Form Assistant

**Helps people fill in official forms in Hausa, Yoruba or Igbo.** Give it a PDF form; it finds the questions, explains each one in your language, takes your answers (typed or spoken), and hands back the filled-in PDF.

![Python 3.11](https://img.shields.io/badge/python-3.11-blue) ![Runs offline](https://img.shields.io/badge/runs-offline%2C%20CPU%20only-green)

<p align="center">
  <img src="docs/guide/img/afan_boxes.jpg" alt="The AFAN membership form with every question (red), answer space (blue) and section heading (green) found automatically" width="520">
  <br>
  <em>A real AFAN membership form, read automatically: questions in red, answer spaces in blue, section headings in green.</em>
</p>

## Why we built it

Bank, government, membership and health forms are written in formal English. Many people would rather read in their own language, or answer out loud instead of writing. This project is a first step towards an assistant that sits beside them: it explains every question in Hausa, Yoruba or Igbo using [N-ATLaS](https://huggingface.co/NCAIR1/N-ATLaS), NCAIR's Nigerian-language model, and writes the answers onto the form in English.

## Features

- **Reads any kind of PDF form**: fillable ones, flat ones with text, and scanned pages.
- **Finds every question** and where its answer goes, and guesses the answer type (text, date, number, yes/no, a choice…).
- **Explains each question in Hausa, Yoruba or Igbo** with N-ATLaS.
- **Answers by voice or by typing** in your language. The answer is turned into English and checked before it goes on the form.
- **Fills the form and checks the result.** Bad answers are refused with a reason, and the original PDF is never overwritten.
- **Private by design.** Everything runs on your own computer, with no internet needed after setup. Audio is never saved.

> **Status: prototype.** The Hausa explanations have had one human review (19 of 21 questions marked correct on the AFAN form). Spoken answers have only been tested with sample transcripts, not real recordings yet.

## Getting started

**You need:** Windows 10/11, Python 3.11, about 10 GB of free disk space for the models, and a microphone if you want to speak your answers. A normal CPU is enough; no GPU needed.

**1. Install the packages**

```bat
git clone https://github.com/1demilade/n-atlas-form-assistant.git
cd n-atlas-form-assistant
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

**2. Download the models** (one time only; after this it all runs offline)

```bat
REM Reads the layout of the form (450 MB)
.venv\Scripts\python.exe -c "import layout_lm; layout_lm.download_models()"

REM N-ATLaS, which writes the explanations (4.9 GB)
.venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; hf_hub_download('tosinamuda/N-ATLaS-GGUF', 'N-ATLaS-GGUF-Q4_K_M.gguf', local_dir='models')"
.venv\Scripts\python.exe model.py --verify
```

**3. (Optional) Speech models**, for spoken answers. These are gated, so first accept their terms on Hugging Face: [Hausa](https://huggingface.co/NCAIR1/Hausa-ASR), [Yoruba](https://huggingface.co/NCAIR1/Yoruba-ASR), [Igbo](https://huggingface.co/NCAIR1/Igbo-ASR).

```bat
.venv\Scripts\hf.exe auth login
.venv\Scripts\python.exe asr.py --lang hausa --download
.venv\Scripts\python.exe asr.py --lang yoruba --download
.venv\Scripts\python.exe asr.py --lang igbo --download
```

Without the speech models you can still type your answers. Without N-ATLaS, the questions are shown in English.

## Usage

### The app

```bat
.venv\Scripts\python.exe -m ui
```

Your browser opens at **http://127.0.0.1:8765**. Pick a language, upload a PDF form, answer the questions, and download the filled PDF. Press **Ctrl+C** in the terminal to stop.

### From the command line

```bat
REM Find the fields on a form
.venv\Scripts\python.exe layout.py Business-Name-Form.pdf --fields fields.json --boxes boxes.png

REM Explain them in Hausa (or yoruba, igbo)
.venv\Scripts\python.exe explain.py Business-Name-Form.pdf --lang hausa

REM Fill the form from your answers
.venv\Scripts\python.exe fill_form.py Business-Name-Form.pdf --form fields.json --answers answers.json
```

The filled copy is saved as `Business-Name-Form_filled.pdf`. `answers.json` maps each field's key to an English answer:

```json
{ "full_name": "Ada Obi", "date_of_birth": "01/02/1990" }
```

### From Python

```python
from layout import analyse_form
from fill_form import fill_form

form = analyse_form("form.pdf")
fill_form("form.pdf", form, {"full_name": "Ada Obi"}, None)   # writes form_filled.pdf
```

## Configuration

Most people won't need any of these.

| Setting | What it does | Default |
|---|---|---|
| `N_ATLAS_MODEL_PATH` | Where the N-ATLaS model file is | `models\N-ATLaS-GGUF-Q4_K_M.gguf` |
| `HAUSA_ASR_PATH`, `YORUBA_ASR_PATH`, `IGBO_ASR_PATH` | Where each speech model is | `models\<Language>-ASR` |
| `ASR_DENOISE` | Set to `0` to turn off noise reduction on recordings | on |
| `NATLAS_UI_KEEP_MINUTES` | How long the app keeps an unused session before deleting it | `120` |
| `NATLAS_UI_IDLE_MINUTES` | How long a model sits unused before it is unloaded (`0` = never) | `30` |
| `python -m ui --port N` | Use another port | `8765` |
| `python -m ui --no-preload` | Load models only when they are first needed | off |

## How it works

```
form.pdf ─► find the fields ─► explain them (N-ATLaS) ─► collect answers ─► fill the form ─► form_filled.pdf
            layout.py          explain.py                 asr.py,            fill_form.py
                                                          voice_answers.py
```

PaddleOCR reads the words on scanned pages and LayoutLM works out which text is a question. Then the answer spaces are found from the lines and boxes drawn on the page. For a deeper tour of the code, see the [code guide](docs/N-ATLAS_Code_Guide.pdf).

## Licences of the models

This project's code calls several models with their own terms. N-ATLaS is built on Llama 3 and falls under Meta's Llama 3 licence. The NCAIR speech models allow research use with up to 1,000 active users; commercial use needs a separate agreement with NCAIR. Check each model's terms before using this beyond research.

## Team

Built during the **NCAIR** internship by:

- Michael Kennedy(MK-53)
- King Akara-Nwaogu
- Dumtochukwu Nwogwugwu
- David Adeyemi
- Abdulhafiz Danladi
- Jesse Dakwat

## Acknowledgements

Thanks to the **National Centre for Artificial Intelligence and Robotics (NCAIR)** for the internship, and for making N-ATLaS and the Hausa, Yoruba and Igbo speech models available. Thanks also to our facilitators, **Stephen Ayuba** and **Victor**, for their guidance throughout the project.
