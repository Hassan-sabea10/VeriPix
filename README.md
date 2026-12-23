# VeriPix

*AI-verified image dataset collection from a text request*

**Author:** Hassan Sabea
**Environment:** Google Colab (Python)
**Status:** Early prototype. Accuracy has not been measured yet.

## Abstract

The tool builds an image set for a subject described in Arabic or English. It plans the search, collects candidates from several sources, removes duplicates, checks each image with computer vision models, and saves the results with a record of source, license and scores.

## Motivation

Manual image collection is slow, and raw search results are often irrelevant, repeated or of unknown license. The project started as a script for seven fixed vehicle accident categories and was redesigned to accept any subject.

## Development Goal

A researcher writes a description and a number, and receives a dataset that is **relevant, documented and auditable**. Four principles guide the design:

1. **Generality:** categories are not limited to a fixed list.
2. **Traceability:** verified and rejected images are logged with a reason.
3. **Precision before quantity:** thresholds are not lowered to reach the target; shortages are reported.
4. **Free to run:** the core pipeline needs no paid API key.

## Pipeline

```mermaid
flowchart TD
    A[1. Configuration] --> B[2. Query Planning]
    B --> C[3. Source Search]
    C --> D[4. Download and Dedupe]
    D --> E[5. AI Verification]
    E --> F[6. Storage and Output]
    F -->|Target not reached| C
```

### Stage 1: Configuration

**Component:** `Config`

Holds user inputs and run limits, and rejects invalid values before work starts.

| Parameter | Purpose | Default |
| --- | --- | --- |
| `query` | Subject to collect | Required |
| `query_en` | Manual translation override | Empty |
| `domain` | Force the subject domain | Auto |
| `scientific_name` | Species name for living things | Auto |
| `target_count` | Number of images | 100 |
| `license_mode` | `open_only` or `any_web` | `open_only` |
| `seed_sites` | Websites to visit first | Empty |
| `min_score` / `review_floor` | Acceptance / review threshold | 0.60 / 0.45 |
| `strong_score` | Acceptance without object detection | 0.80 |
| `min_object_area` | Minimum object share of the image | 0.05 |
| `min_side` | Minimum side in pixels | 320 |

### Stage 2: Query Planning

**Component:** `build_plan`

- Translates Arabic locally with `opus-mt-ar-en`.
- Extracts full noun phrases (such as `washing machine`) and count conditions.
- Determines the domain with WordNet, and looks up scientific names in Wikidata.
- Generates search queries using synonyms, viewpoints, places and lighting.
- Generates positive prompts and negative prompts (drawings, toys, logos, look-alikes).

**Output:** an editable `plan.json`.

### Stage 3: Source Search

**Components:** `build_sources`, `DOMAIN_SOURCES`, `Scheduler`

Each source adapter implements `search(query, page)` and returns candidates in one format.

| Domain | Specialized sources |
| --- | --- |
| Plants | iNaturalist, GBIF, PlantVillage for leaf diseases (`any_web` only) |
| Animals | iNaturalist, GBIF |
| Vehicles, people, objects | Open Images, Wikimedia Commons categories |
| Space / Art | NASA / The Metropolitan Museum of Art |

General sources follow: Wikimedia Commons and Openverse, then Pexels and Pixabay when keys are provided, then `ddgs` in `any_web` mode. The scheduler favors sources with higher acceptance rates and disables a source after five consecutive failures.

### Stage 4: Download and Dedupe

**Components:** `download`, `check_integrity`, `BKTree`

- Parallel download with eight threads, up to 25 MB per file.
- Integrity, size and aspect ratio checks.
- Exact duplicates detected by **SHA-256**.
- Visual duplicates detected by a 256-bit **pHash** (Hamming distance of 9 or less) searched in a BK-tree.

### Stage 5: AI Verification

**Components:** `ClipScorer`, `BioClipScorer`, `YoloeDetector`, `Verifier`

| Model | Question it answers |
| --- | --- |
| CLIP ViT-B/32 | Does the image match the request better than the negative prompts? |
| BioCLIP | Is this the requested species or a similar one? |
| YOLOE | Is the object present, how many, and how large? |

Decision rules for general objects:

- CLIP score below 0.45: rejected.
- Object detected with the required count and size: accepted from 0.60, otherwise review.
- Object not detected in a simple request: accepted from 0.80, otherwise review.
- Scenes (collision, fire and similar) with no detection go to review.

For living things, the lowest of the CLIP and BioCLIP scores is used. A plant without a scientific name is never accepted automatically.

### Stage 6: Storage and Output

**Components:** `Storage`, `collect`

```text
ImageCollector/<request>/
├── accepted/        verified images
├── review/          images that need human judgment
├── plan.json        search and verification plan
└── manifest.jsonl   one record per logged image
```

The manifest stores source, URL, license, author, scores and hashes, and allows a run to resume without duplicates. Collection stops when the target is reached, sources run out, or 30 candidates per requested image have been checked.

## Usage

1. Upload `universal_image_collector_colab.ipynb` to Google Colab.
2. Run the installation, library and definition cells.
3. Enter the request, count and contact email in the input form.
4. Run the setup cell and review `plan.json`.
5. Run the self-test, then the collection cell.

## Validation Status

**Tested:** the notebook cells in a simulated Colab environment with random weights for CLIP, BioCLIP and translation; resume, duplicate removal and decision rules on local data; YOLOE on sample images.

**Not tested:** real Colab runtime, real CLIP, BioCLIP and translation weights, live image sources, and acceptance accuracy.

## Limitations

- Thresholds are initial and uncalibrated. A CLIP score is not a probability of correctness.
- Results are weaker for rare objects, specific individuals, exact models and abstract concepts.
- The requested count is not guaranteed.

## Roadmap

The features below are **planned and not yet implemented**.

**Before Phase 1:** run the current version in real Colab, test the live sources, measure precision by manually reviewing 50 accepted images per request, and calibrate the thresholds.

### Phase 1: Prompt-Based Requests

The user describes the dataset in free text, in the style of a system prompt:

```text
Collect 200 real photos of tomato leaves with early blight.
Outdoor field conditions only. One main leaf per image.
Exclude drawings, diagrams and watermarked images. Open licenses only.
```

- A language model converts the request into a structured `plan.json`: subject, count, conditions, exclusions and license mode.
- The user reviews and approves the plan before collection starts.
- A vision-language model checks each candidate against every written condition.
- Follow-up instructions refine the plan, for example "more close-ups".
- The prompt cannot override safety and licensing settings.

### Phase 2: Agriculture and Environment Specialization

The general collector becomes a specialized research assistant for crops, plant diseases, pests, weeds, soil, water and wildlife.

**Domain understanding**

- Multilingual agricultural terms (including Arabic) through the FAO AGROVOC thesaurus.
- Scientific names through the GBIF taxonomy, and pest and pathogen codes through EPPO.
- Crop growth and ripening stages described with the BBCH scale.
- A glossary that links local and common names to scientific names.

**Accurate data**

- Priority for scientific and expert-reviewed sources.
- Species checks with BioCLIP, and specialized disease models where validated ones exist.
- Uncertain diagnoses are sent to expert review.
- Each image keeps its source, license, and location and date when the source provides them.

**How it helps researchers**

| Researcher need | What VeriPix offers |
| --- | --- |
| Building a dataset takes weeks | Automated search, filtering and deduplication |
| Unclear image origin | A manifest with source, license and author |
| Results hard to reproduce | A saved search plan and verification scores |
| Few images of local crops, such as date palm | Targeted search and a clear report of data gaps |
| Terms differ between languages and fields | Unified scientific names and terminology |

### Phase 3: Two Operating Modes

| Mode | Function |
| --- | --- |
| **Collect** | Gathers and verifies images for research and training |
| **Detect and Monitor** | Analyzes field photos or video and reports crop condition |

In monitoring mode the system will:

- Detect and count fruits, and classify them as **ripe**, **unripe** or **diseased**.
- Mark each finding on the image with a confidence score.
- Track changes between visits to the same field.
- Produce simple reports in Arabic and English.

Example report layout (illustrative values, not results):

| Field | Fruits seen | Ripe | Unripe | Suspected disease |
| --- | --- | --- | --- | --- |
| Tomato, row 3 | 120 | 72 | 41 | 7 |

**Benefits to farmers:** choosing harvest time, estimating visible yield, spotting suspected disease early, and directing inspection to the affected rows. The reports support decisions and do not replace an agronomist's diagnosis.

This mode requires detection models trained and validated on labeled field images of each crop. The current general models are not sufficient for it.

### Phase 4: Automatic Labeling for Training

Every accepted image receives a label as it enters the dataset.

- **Class labels** from the request and verification results.
- **Bounding boxes and segmentation masks** from the object detector.
- **Attributes** such as ripeness stage and disease name, when a validated model supports them.
- Export in **YOLO**, **COCO** and classification folder formats, with train, validation and test splits.
- Near-duplicate images are kept within a single split to prevent data leakage.
- Low-confidence labels are flagged for human correction before training.

Automatic labels are pre-labels. A reviewed sample is needed before using them for training or evaluation.

**Dependency:** Phase 4 supplies the training data for the monitoring mode, so its labeling work starts before the Phase 3 models are trained.

## Licensing and Responsible Use

`open_only` accepts images with a stated license, including non-commercial (NC) and no-derivatives (ND) licenses. Check the `license` field before redistribution. Images from `any_web` may be copyrighted. Images of people raise privacy concerns separate from licensing.

The project depends on Ultralytics, licensed under **AGPL-3.0**, which affects how this repository may be licensed and distributed.
