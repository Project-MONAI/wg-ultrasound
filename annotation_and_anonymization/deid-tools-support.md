# DICOM De-identification Tools — Support Catalog

A comparison of DICOM de-identification tools, evaluated for use in an automated, Python-based de-identification pipeline. Each tool is scored on whether it's a Python package, whether it runs asynchronously in batch mode, whether it removes PHI from both metadata and burnt-in pixels, whether it's built on MONAI, and how easily it plugs into a MONAI workflow.

**Legend:** ✅ Yes · ❌ No · ❓ Unclear/unverified · *Partial —* conditional, with the caveat stated in the cell.

| Tool | Is it a Python package? | Can it run asynchronously in batch mode? | Does it de-identify metadata and burnt-in pixels? | Is it built on MONAI? | Can it be easily plugged into MONAI? |
|---|---|---|---|---|---|
| SlicerUltrasound Anonymize | Partial — Python, but a 3D Slicer extension; not pip-installable, runs inside the Slicer app | Partial — only through the Slicer runtime; no standalone CLI | Metadata ✅ · Pixels ✅ (AI crops everything outside the ultrasound fan) | ❌ No | ❌ No — needs the Slicer app running |
| RSNA + DicomPixelAnonymizer (CTP - Clinical Trial Processor) | ❌ No — Java (Clinical Trial Processor) | ✅ Yes — Clinical Trial Processor is a queue-based processing pipeline | Metadata ✅ (Anonymizer) · Pixels ✅ (DicomPixelAnonymizer) | ❌ No | ❌ No — Java service, external to Python |
| RSNA Anonymizer (Python) | ✅ Yes — PyPI `rsna-anonymizer` | Partial — has a headless mode, but it's really a Tkinter desktop app, not built for pipelines | Metadata ✅ · Pixels ✅ (OCR) | ❌ No | ❌ No — desktop-app architecture |
| Deidentify (`deid`, pydicom) | ✅ Yes — PyPI `deid` | ✅ Yes — importable API, fully scriptable | Metadata ✅ · Pixels ✅ (coordinate-based cleaning) | ❌ No | ✅ Yes — wrap as a MONAI transform |
| DICOMCleaner | ❌ No — Java (PixelMed), GUI-only | ❌ No — GUI only, no CLI | Metadata ✅ · Pixels ✅ but manual (you draw the boxes by hand) | ❌ No | ❌ No |
| Kitware `dicom-anonymizer` | ✅ Yes — PyPI `dicom-anonymizer` | ✅ Yes — CLI + importable | Metadata ✅ · Pixels ❌ | ❌ No | ✅ Yes (tags only — adds no pixel redaction) |
| MS Presidio Image Redactor | ✅ Yes — PyPI `presidio-image-redactor` | ✅ Yes — importable + Docker/REST service | Metadata ❌ · Pixels ✅ (OCR) | ❌ No | ✅ Yes — wrap as a transform |
| Stanford MIRC-CTP IRT | ❌ No — Java (CTP) | ✅ Yes — CTP pipeline | Metadata ✅ · Pixels ❓ unclear — you couldn't get it to remove burnt-in text | ❌ No | ❌ No — Java service |
| `dcm4che-tool-deidentify` | ❌ No — Java | ✅ Yes — CLI, scriptable | Metadata ✅ · Pixels ❌ | ❌ No | ❌ No — Java CLI, external to Python |
| RSNA Anonymizer (legacy Java) | ❌ No — Java | Not applicable — marked as SKIP (superseded by the Python version) | Not evaluated — marked SKIP | ❌ No | ❌ No |
| See-Mode DICOM Anonymizer | ❌ No — browser-based web app | ❌ No — manual upload through a web UI | Not verified — web tool, capabilities not confirmed | ❌ No | ❌ No |
| Lethe DICOM Anonymizer | ❌ No — Java (wraps RSNA CTP) | Partial — inherits CTP's pipeline, but it's a packaged Java app, not a library that can orchestrate | Metadata ✅ (via CTP) · Pixels ❌ | ❌ No | ❌ No |
| ARX Data Anonymization Tool | ❌ No — Java (GUI + Java library) | Partial — scriptable only through its Java API, not Python | Neither — built for structured/tabular data (k-anonymity), not DICOM images | ❌ No | ❌ No — wrong data domain |
| `dicompixelanon` (SMI) | Partial — Python, but repo-only (install from source, not on PyPI) | ✅ Yes — scriptable Python | Metadata ❌ · Pixels ✅ (OCR) | ❌ No | ✅ Yes — wrap as a transform |
| `medical_image_deidentification` (TIO-IKIM) | Partial — Python, repo-only (install from source) | ✅ Yes — scriptable | Pixels ✅ (burnt-in text) · Metadata — verify in the repo | ❌ No | ✅ Yes — wrap as a transform |
| `dicomParser` (cornerstone.js) | ❌ No — JavaScript/npm | ❌ No — JS library, and not a de-id tool | Neither — it only parses DICOM, it doesn't de-identify | ❌ No | ❌ No |
| MIC-DICOM-Deidentifier (MIDI-B) | Partial — Python, repo-only (install from source) | ✅ Yes — scriptable | Metadata ✅ · Pixels ✅ (MIDI-B covers both) | ❌ No | ✅ Yes — wrap as a transform |
| Google Healthcare API | ❌ No — managed cloud service (reachable via a Python client, but not a package itself) | ✅ Yes — async long-running operations across whole DICOM stores | Metadata ✅ (tag profiles) · Pixels ✅ (`REDACT_SENSITIVE_TEXT` / `REDACT_ALL_TEXT`) | ❌ No | Partial — only as an external API call, not an in-process transform |
| BurnedInOCRAnonymizer | Partial — Python, repo-only (install from source) | ✅ Yes — scriptable | Metadata ❌ · Pixels ✅ (OCR specialist) | ❌ No | ✅ Yes — wrap as a transform |
| dicognito | ✅ Yes — PyPI `dicognito` (module + CLI) | ✅ Yes — importable API + CLI over whole trees/globs | Metadata ✅ · Pixels ❌ | ❌ No | ✅ Yes — wrap `Anonymizer.anonymize()` as a transform |
