# Browser extension and local service

A Chrome extension and a small service on the same computer. The extension holds a text that a page writes to the clipboard, the service judges the page before the copy, the page after it and the text with the trained detector, and the text is then handed over or held back with a warning. Nothing leaves the computer and nothing that was copied is run.

## Start

The service needs the trained detector, which is not part of this repository. It is made with the scripts in `code/`:

1. Unpack the archives into the folder that holds `code/` and build the small pictures and image features with `code/thumbs.py` and `code/embed.py`.
2. Train with `code/pastegate_vl.py` under the name `vl2` and with `TABLE=table3`; it writes `out/pastegate_vl2.pt`. The language model Qwen3.5-2B is expected in the local Hugging Face cache.
3. Run `python export_live.py .. vl2 100` once; it writes the character channel `char_channel.joblib`.

Then:

1. Run `start_service.cmd` and wait for the line `ready ... on http://127.0.0.1:8765`. Windows 10 or 11 is needed for the text recognition, and an NVIDIA card with 8 GB is enough.
2. In Chrome open `chrome://extensions`, switch on **Developer mode**, press **Load unpacked** and choose the folder `extension`.
3. Press the button of the extension to see the last checks, or to check two screenshots and a text by hand.

If the service is not running, the extension shows `off` and copied texts are handed over as usual.

Python packages: flask, torch, transformers, peft, scikit-learn, pandas, joblib, pillow, and playwright for the tests.

## Files

| File | Content |
|---|---|
| `service.py`, `templates/home.html`, `ocr_worker.ps1` | the Flask service, its page and the text reader of Windows |
| `extension/` | `hook.js` holds the text inside the page, `guard.js` hands it over or shows the warning, `background.js` takes the screenshots and asks the service |
| `export_live.py` | writes the character channel (`char_channel.joblib`) and a list of stored events for the replay (`replay_list.json`) |
| `replay.py` | shows stored test events as local pages in a test browser and records verdict and times (`replay_rows.jsonl`); needs the service in test mode |
| `test_function.py` | checks each way of copying outside test mode |
| `start_service.cmd` | starts the service |

## Limits

Not checked: a text that the visitor selects and copies by hand, pictures, and texts copied in other programs. A page that looks for the extension could try to avoid the script that holds the text. A warning can be wrong in both directions, so a command from a web page should never be run only because it was passed.
