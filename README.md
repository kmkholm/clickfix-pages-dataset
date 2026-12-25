# ClickFix lure pages and benign look-alike pages: screenshots, page text and copied commands

Web pages of the ClickFix (paste-and-run) social engineering technique and the benign pages that such a lure imitates. Every page is kept as one copy event: a screenshot before the click, a screenshot after it, the text read from both screenshots and the text that the page placed on the clipboard. The collection is meant for training and testing detectors that judge a page together with the command it copies.

Author: Mohammed Tawfik, Ajloun National University, Jordan (ORCID 0000-0002-1227-387X).

## Sources

**Lure records: ClickFix Hunter.** The lure records (host name, address, time first seen, copied text and the two screenshots) were obtained from [ClickFix Hunter](https://clickfix.carsonww.com), a public tracker of ClickFix pages. They cover 17 August 2025 to 24 December 2026: 6,910 records with 12,981 distinct screenshots, stored here as WebP. These records and screenshots are the work of that tracker and of its maintainer. They are included here for research on detection, and anyone who uses them should cite ClickFix Hunter as their source.

**Benign pages: own captures.** The benign pages were captured by the author in December 2026 with a headless Chromium browser (Playwright, window of 1366 x 768 pixels). They are genuine human checks returned by popular sites of the [Tranco](https://tranco-list.eu/list/N4ZGW) ranking (list N4ZGW) in light and in dark mode, pages that blocked the automated request, ordinary home pages, and install and documentation pages of developer tools, on which every copy button was pressed and the copied text was caught inside the page. A human check was photographed and never pressed or solved, no cookie banner was accepted, and no command of either side was run.

## The table

`out/rows_table3.parquet` (inside `records.zip`) holds the 12,067 records prepared for training and testing, one row per copy event.

| Column | Content |
|---|---|
| `y` | 1 lure, 0 benign |
| `kind` | `clickfix`, `check`, `blocked`, `install`, `ordinary` |
| `host` | host name of the page |
| `date` | day first seen (lures only) |
| `command` | the copied text |
| `test` | `False` training, `True` test |
| `before`, `after` | names of the two screenshots |

| Kind | Training | Test | All |
|---|---:|---:|---:|
| ClickFix lures | 3,606 | 2,824 | 6,430 |
| Human checks | 631 | 580 | 1,211 |
| Blocked requests | 106 | 107 | 213 |
| Install and documentation pages (copy events) | 1,704 | 1,644 | 3,348 |
| Ordinary pages | 443 | 422 | 865 |
| All | 6,490 | 5,577 | 12,067 |

Lures first seen up to 30 June 2026 are training records and lures first seen from 1 July 2026 are test records. Benign records are split by a hash of the site, so that no site lies on both sides. A site is the last two labels of the host name. Tracker records without two readable screenshots, and later lures whose site already occurs in the training period, are left out of the table and remain in the raw records.

## Files

| File | Content |
|---|---|
| `records.zip` | the table; the raw tracker records by day (`data/days/DATE.json.gz` with `date`, `total` and `rows`; each row has `domain`, `url`, `timestamp`, `clipboardContent`, `captchaFound`, `clipboardHijacked`, `malicious`, `pageTitle`, `metadata`, `before`, `after`); the raw capture records of the benign pages (`data/benign_check.jsonl`, `benign_dark.jsonl`, `benign_site.jsonl`, `benign_doc.jsonl`, `benign_pairs.jsonl`, `benign_pairs2.jsonl` with address, status, title, visible text, copied texts and screenshot names); the address lists used for the benign captures (`data/lists`) |
| `page_text.zip` | the text read from the upper 768 pixel rows of every screenshot with the text recognition engine of Windows (`out/ocr/*.jsonl` with `id` and `text`) |
| `lure_screenshots/lure_screenshots_01.zip` to `_41.zip` | the 12,981 screenshots of the tracker records (`data/shots/NAME.webp`) |
| `benign_screenshots/benign_screenshots_01.zip` to `_46.zip` | the 5,516 screenshots of the benign pages (`data/shots_benign/NAME.webp`) |
| `code/` | the scripts that collected the records, captured the benign pages, read the text, assembled the table, built changed copies of the lures in which parts are exchanged with benign parts, and trained and tested page-and-command detectors (Python with PyTorch, Transformers, PEFT, scikit-learn and LightGBM; PowerShell for the text recognition) |
| `live/` | a Chrome extension (English and Arabic) with a local Flask service that checks a text at the moment a page writes it to the clipboard; see `live/README.md` |

Every archive is self-contained and carries its paths. Unpacking all of them into the folder that holds `code/` restores the layout that the scripts expect. The small pictures and image features used by the scripts are rebuilt with `code/thumbs.py` and `code/embed.py`.

## Caution

The copied texts of the lure records are real malicious commands, and many of the addresses in them were live when they were collected. They are given as text for analysis only. They must never be pasted into a terminal or a Run dialog, and the addresses must not be opened.

## Rights and citation

The benign captures, the table, the page text and the code are the author's and may be used under the Creative Commons Attribution 4.0 International licence (CC BY 4.0). The lure records and their screenshots come from ClickFix Hunter and remain with its maintainer; cite the tracker (https://clickfix.carsonww.com) whenever they are used. The benign screenshots show public pages of third parties, whose names and marks remain with their owners.
