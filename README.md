# HaithamPix

**Intelligent Dataset Collection, Preparation, and Training for Custom Agricultural and Environmental Detection Models**

**Team:** HaithamPix
**Environment:** Python, Google Colab
**Status:** Early prototype. Accuracy has not been measured yet.

## Overview

HaithamPix starts from a written request in Arabic or English. It collects images, checks that they match the request, removes duplicates, and records where each image came from. Our goal is to continue from there: annotate the images with human review, build a dataset, and train a model for the task the user defined.

Collection is general and works with any subject. Our deep specialization is agriculture and the environment. We aim for models that go beyond naming a plant: they should tell whether a fruit is ripe or unripe, recognize diseases, and identify visible environmental conditions.

**Intended users:** researchers, developers and farmers.

## Project at a glance

```mermaid
flowchart TD
    U["User request<br/>Arabic or English"] --> W["Web image sources"]
    U --> O["Open research datasets<br/>Zenodo, Kaggle (planned)"]
    W --> V["Verification and cleaning"]
    O --> V
    V --> A["Annotation with expert review"]
    A --> D["Dataset<br/>train, validation, test"]
    D --> T["Model training<br/>ResNet, EfficientNet, YOLO"]
    T --> G["Agriculture models<br/>species, ripeness, disease, pests, weeds"]
    T --> E["Environment models<br/>water, waste, soil, vegetation, wildlife"]
    G --> B["Researchers, developers, farmers"]
    E --> B
```

## Specialization: agriculture and environment

These are the target tasks. The models are not trained yet.

| Area | Task | Example classes |
| --- | --- | --- |
| Agriculture | Plant and crop identification | tomato, cucumber, date palm |
| Agriculture | Ripeness | unripe, ripening, ripe |
| Agriculture | Disease | healthy, early blight, late blight |
| Agriculture | Pests and weeds | insect pest, weed, crop |
| Environment | Water surface condition | clear, algae cover, floating waste |
| Environment | Waste and pollution | plastic, metal, mixed waste |
| Environment | Visible soil condition | cracked, eroded, salt crust |
| Environment | Vegetation cover | dense, sparse, bare, burned |
| Environment | Biodiversity | bird and wild animal species |

Disease and environment labels require expert review.

## Planned models

| Task type | Models | Use |
| --- | --- | --- |
| Classification | ResNet, EfficientNet | Ripeness, disease and species |
| Object detection | YOLO | Locating fruits, pests, weeds and waste |
| Segmentation | YOLO segmentation | Outlining leaf damage, water and vegetation areas |

## What we want to build

```mermaid
flowchart LR
    A[1. Task Understanding] --> B[2. Intelligent Search]
    B --> C[3. Data Collection]
    C --> D[4. Verification and Cleaning]
    D --> E[5. Data Annotation]
    E --> F[6. Dataset Generation]
    F --> G[7. Model Training]
    G --> H[8. Evaluation and Export]
```

| Stage | Goal | Status |
| --- | --- | --- |
| 1. Task Understanding | Read the request, subject and image count | Basic version implemented |
| 2. Intelligent Search | Translate the request and generate search queries | Implemented in the prototype |
| 3. Data Collection | Gather images from several sources | Implemented in the prototype |
| 4. Verification and Cleaning | Check relevance and remove duplicates | Implemented in the prototype |
| 5. Data Annotation | Class labels and bounding boxes with human review | Planned |
| 6. Dataset Generation | Train, validation and test splits, YOLO and COCO export | Planned |
| 7. Model Training | Train a custom model on the dataset | Planned |
| 8. Evaluation and Export | Measure accuracy and export the model | Planned |

## What we have now

```mermaid
flowchart TD
    subgraph BUILT["Built: working prototype"]
        direction TB
        Q["Text request"] --> P["Query planning"] --> C["Source search"] --> X["Download and deduplication"] --> V["AI verification"] --> R["Accepted and review folders<br/>with manifest"]
    end
    subgraph NEXT["Planned"]
        direction TB
        N["Annotation"] --> S["Dataset splits and export"] --> M["Model training"] --> K["Evaluation"]
    end
    BUILT --> NEXT
    classDef done fill:#d8f0dc,stroke:#2e7d32,color:#10331a
    classDef todo fill:#eeeeee,stroke:#777777,color:#222222,stroke-dasharray:4 3
    class Q,P,C,X,V,R done
    class N,S,M,K todo
```

| Component | Function | Tools |
| --- | --- | --- |
| Configuration | Holds and validates user settings | `Config` |
| Query Planning | Translation and query expansion | opus-mt-ar-en, WordNet, Wikidata |
| Source Search | Queries general and specialized sources | Wikimedia Commons, Openverse, iNaturalist, GBIF and others |
| Download and Deduplication | Removes exact and visual duplicates | SHA-256, pHash, BK-tree |
| AI Verification | Checks whether an image matches the request | CLIP, BioCLIP, YOLOE |
| Storage and Output | Saves results with source, license and scores | `accepted/`, `review/`, `plan.json`, `manifest.jsonl` |

## Sample outputs

| Folder | Content |
| --- | --- |
| [General collection (ImageCollector)](https://drive.google.com/drive/folders/1ubfoSRSknCgX-i1cpZnDheOeCmiBw_Df?usp=drive_link) | Plant, animal, agriculture and environment samples |
| [Crashed cars](https://drive.google.com/drive/folders/1Qzj3MgAGpREojRkq_aOA8xOe_6Z1o4GP?usp=drive_link) | General object samples |
| [Motorcycles](https://drive.google.com/drive/folders/1nPNNFpDis9S53e236O2PPjvRmKqqBd6D?usp=drive_link) | General object samples |
| [Trucks](https://drive.google.com/drive/folders/13_lBaBzTHhSLi1D--YpupVkgysJWYr_k?usp=sharing) | General object samples |

These are example results. They have not been fully reviewed and are not a validated training dataset.

## Known limitations

- Acceptance accuracy has not been measured, and the thresholds are not calibrated.
- A plant disease named in the request is not reliably verified. Images of another disease may be accepted.
- `open_only` accepts any non-empty license text, so check each license manually.
- Some multi-word and plural requests are not interpreted correctly.

## Future plans

1. Fix the request handling, disease verification and license filter.
2. Review 50 accepted images per request and report precision.
3. Add a review and annotation screen for experts.
4. Export datasets with splits, keeping similar images in the same split.
5. Train classification models (ResNet, EfficientNet) for ripeness and disease, starting with one crop.
6. Add YOLO detection for fruits, pests, weeds and waste.
7. Extend the same workflow to environmental tasks.
8. Give researchers access to openly licensed datasets published on Zenodo, Kaggle and similar repositories. Only datasets whose license permits reuse will be included, with their original license and citation.

## Licensing and responsible use

Images belong to their original owners. Check the license and source of every image before reuse or redistribution. Images that show people or vehicle plates may also raise privacy concerns.

The project depends on Ultralytics, which is licensed under AGPL-3.0.
