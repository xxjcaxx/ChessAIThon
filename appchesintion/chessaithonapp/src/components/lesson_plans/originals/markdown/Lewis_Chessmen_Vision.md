## Introduction

**Challenge:** Can learners teach an AI to recognise chess pieces that look nothing like a modern Staunton set – the 12th-century Lewis Chessmen – and prove, with measured evidence, how much the model improves and where it still fails?

**Heritage source:** the Lewis Chessmen, found in 1831 at Uig on the Isle of Lewis (Scotland) and dated to the late 12th–early 13th century. The hoard contains 78 chess pieces, carved mostly from walrus ivory and some from sperm whale teeth, probably in Trondheim, Norway. Kings and queens sit enthroned, bishops wear a mitre and hold a crozier, knights ride small horses, and the rooks are standing warriors ("warders"). The pieces are held by the British Museum and National Museums Scotland.

**The AI task:** image classification of single pieces (king, queen, bishop, knight, rook, pawn) from photographs or a live webcam, using transfer learning on a small pretrained neural network. Groups first show the "blind spot" of a model trained only on Staunton pieces, then build a multi-style dataset and retrain. As an extension, the same method is tested on other non-standard sets (e.g. the Bauhaus set).

**Chess component – a "Viking" game:** Magnus Carlsen (White, aged 13, Norway) vs Sipke Ernst, Corus Group C, Wijk aan Zee, 24 January 2004, 1–0: three sacrifices against the black king. Checkpoint: position after 17...c5, White to move.

**Competence focus:** data collection and labelling, machine learning in Python, evaluation and critical interpretation of AI results, chess calculation, cultural heritage awareness and teamwork in technical roles.

**Picture and link to the platform**

Lewis Chessmen: a rook ("warder") and a queen. Photographs by the author of this lesson plan, also included in the Starting Kit for the handout and for testing the scripts.

### Running test position of the chess activity

**Checkpoint, White to move:** 3r1rk1/pp2bpp1/4pn1p/q1p1N2P/3P1B2/8/PPP1QPP1/1K1R3R w - - 0 18

The Scenario is available on the Chess Minds Platform

## Subjects

- ☒ Coding
- ☒ Artificial Intelligence
- ☒ Transversal competences

Python (PyTorch/torchvision, Pillow, OpenCV), image classification and transfer learning, chess tactics (sacrifices, mating attack), medieval history and cultural heritage, with interdisciplinary links to migrations, biology and design.

## Planning and organization

- ☐ Individual
- ☐ Peer (2 students)
- ☒ Small Groups (3–4 students)
- ☒ Entire Class Group

**Suggested class:** VET students (ICT / computing profiles) with basic Python. Equipment: PCs with Python 3.10+, at least one webcam per group, internet access for the first run (the pretrained network is downloaded automatically), a Staunton set and – ideally – a Lewis Chessmen replica set; printed photos can replace the replica for a first test.

**Rotating roles inside each group:**

- **Heritage & Chess Analyst** – leads the research on the Lewis Chessmen, defines the visual features of each piece and leads the game analysis.
- **Data Engineer** – plans and collects the photos, applies the photo protocol and runs prepare_dataset.py.
- **ML Engineer** – trains the models with train_classifier.py and documents settings and results.
- **QA Tester** – keeps the test photos separate, runs evaluate.py and the webcam challenge, and reports errors.

## Time

4 lessons × 90 minutes (360 minutes), plus about 2 hours outside class to photograph pieces and prepare the presentation.

**Session 1:** heritage research and the AI blind spot (no-code baseline); **session 2:** building a multi-style dataset; **session 3:** training, evaluation and webcam test in Python; **session 4:** the "Viking" game analysis, Battle of the Bots and reflection.

## Challenge description

An image classifier learns visual features from its training data. A model trained only on Staunton pieces has never seen an enthroned ivory king or a warrior-shaped rook, and is expected to fail on them: this is called a domain shift. Groups measure this blind spot, then improve the model with their own data and document the result.

**Practical success criteria:**
1. a baseline: accuracy of a Staunton-only model on Lewis test photos
2. a labelled dataset covering both styles and all six pieces (target ≥ 20 original photos per piece and style, minimum 8), built with the photo protocol
3. a retrained model and its confusion matrix
4. a before/after comparison on the same test photos, taken in a separate session and never used for training
5. a live webcam demonstration

The goal is not 100% accuracy but an honest, reproducible measurement. Expected difficulties are part of the learning: Lewis kings, queens and bishops are all seated figures and are easily confused. A small, well-explained improvement meets the task; a high score on photos that leaked into the training set does not.

## Activities

### Session 1 – Heritage and the AI blind spot

**Step 1 – Set the problem (10 min).** Teacher shows the Lewis photos next to a Staunton set: "Would an AI recognise this queen?" Short introduction to image classification.

**Step 2 – Heritage research (25 min).** With the student handout, groups complete the visual feature table: how each Lewis piece can be recognised, how it differs from Staunton, which confusions are likely.

**Step 3 – No-code baseline (35 min).** In Teachable Machine (Image Project), each group trains a six-class model with the webcam using Staunton pieces only, then shows it the Lewis photos or replicas and records the predictions.

**Step 4 – Discuss (20 min).** Why does the model fail? Teacher introduces training data, domain shift and transfer learning (a network pretrained on millions of images, retrained for our six classes – the same idea used by Teachable Machine and by the kit scripts).

**Outside class:** photograph pieces following the photo protocol.

### Session 2 – Building a multi-style dataset

**Step 5 – Plan (15 min).** Classes, target numbers, backgrounds and light; a separate test session is scheduled and the test photos are stored apart.

**Step 6 – Collect (35 min).** Photos with phones, or with the webcam using webcam_classify.py --collect (keys 1–6 save a frame with its label); optional museum images, recording source and licence.

**Step 7 – Prepare (25 min).** prepare_dataset.py splits original photos into training and validation, creates augmented variants and writes labels.csv. Groups read the class counts and the warnings, and fill in the dataset card.

**Step 8 – Test session (15 min).** The QA Tester takes the test photos (new day, light or background) and stores them in data/test/_style_/_piece_/.

### Session 3 – Training and evaluation in Python

**Step 9 – Train (30 min).** The ML Engineer trains two models: Staunton-only (baseline) and Staunton + Lewis, recording settings and accuracy in the training log.

**Step 10 – Evaluate (30 min).** evaluate.py on the same test photos for both models: accuracy by style and piece, confusion matrices, list of errors. Groups explain the most frequent confusions using the feature table.

**Step 11 – Webcam test (20 min).** Live recognition with webcam_classify.py; uncertain predictions (below 60%) are discussed.

**Step 12 – Improve (10 min).** Each group decides one improvement (more photos of a confused class, new backgrounds, --unfreeze) and, if time allows, retrains.

### Session 4 – The "Viking" game and the Battle of the Bots

**Step 13 – Game analysis (35 min).** Groups replay Carlsen–Ernst in the viewer (ideally also on the board with the Lewis replica). Checkpoint after 17...c5: each learner writes two candidate moves before 18.Ng6! is revealed; groups then analyse the three sacrifices (18.Ng6, 21.Bxh6, 22.Rxh6+) and the final mate.

<div style="width:800px">
<chess-board data-fen="3r1rk1/pp2bpp1/4pn1p/q1p1N2P/3P1B2/8/PPP1QPP1/1K1R3R w - - 0 18"></chess-board>
</div>


**Step 14 – Battle of the Bots (35 min).** Each group presents its before/after table; another group shows pieces to its webcam (including, as an extension, a piece from a non-standard set such as a Bauhaus piece) and records the results.

**Step 15 – Reflect (20 min).** Individual reflection and peer/self-assessment; each group chooses one interdisciplinary link for further study.

## Learning Objectives

**Knowledge:** describe the origin, materials and iconography of the Lewis Chessmen; explain how a neural network classifies images, what transfer learning and data augmentation are, and why a domain shift causes errors; recognise sacrifice patterns in a mating attack.

**Skills:** collect and label an image dataset following a protocol; run Python scripts to prepare data, train, evaluate and deploy a classifier on a webcam; read a confusion matrix; calculate chess variations in SAN.

**Competences:** (WP2) problem analysis and design; use of digital tools and chess formats; evidence-based evaluation of an AI system; teamwork in specialised roles; communication of technical results. Transversal: careful observation, critical thinking, responsible use of images and data, reflection.

**Observable evidence:** each group submits the feature table, the baseline results, a dataset card, training logs, before/after evaluation with confusion matrices and a webcam demonstration; each learner explains one recognition error and one move of the game.

## Interdisciplinary links

Short cross-curricular hints for further study (optional extension or joint project with other teachers).

**History – a Norse kingdom in Scotland.** When the hoard was buried, Lewis belonged to the kingdom of Norway and its culture mixed Gaelic and Scandinavian elements. The Hebrides passed to Scotland only with the Treaty of Perth (2 July 1266), after the Battle of Largs (1263). Further study: the Kingdom of the Isles; why the chessmen look Scandinavian although they were found in Scotland.

**Migrations – the Norse world on the move.** Norse seafarers settled the Scottish islands, Iceland and Greenland, and reached Newfoundland. The walrus ivory of the chessmen probably came from Greenland and passed through Trondheim, the archbishopric that included Norse Greenland. Further study: trade routes of "sea ivory"; how migration and trade carried objects, people and games across the North Atlantic.

**Biology – walrus, ivory and protected species.** Walrus tusks are elongated canine teeth; some chessmen were carved from sperm whale teeth. Today the walrus is listed as Vulnerable on the IUCN Red List, mainly because climate change reduces the sea ice it depends on, and international trade in walrus ivory is regulated by CITES (Appendix III since 1975). Further study: why a medieval luxury material is now protected; adaptations of marine mammals; replicas in resin as an ethical alternative.

**Art and design – form and function.** The Lewis pieces are figurative; the Bauhaus set designed by Josef Hartwig (1922–24) reduces each piece to geometric shapes that suggest how it moves. Further study: compare the two sets and predict which one an AI trained on Staunton would find harder – then test it.

## Assessment

**Formative:** observation during group work (protocol respected, test photos kept separate, evidence-led discussion, responsible use of generative AI for code) and teacher questions at the end of each session (feature table, dataset card, training log, evaluation).

**Summative (100%):**

- **20%** – Heritage analysis and baseline audit: feature table (10%); baseline results and explanation of the blind spot (10%).
- **25%** – Dataset: quality and balance of photos, labels, sources and licences (15%); correct preparation and separation of test photos (10%).
- **30%** – Model and evaluation: documented training of both models (10%); before/after evaluation with confusion matrices (15%); webcam demonstration (5%).
- **10%** – Game analysis: checkpoint candidates and explanation of the sacrifices in legal SAN.
- **15%** – Presentation and collaboration: group presentation and answers (10%); individual reflection and peer/self-assessment (5%).

**Performance indicators:** meeting the task means a measured, reproducible and honestly interpreted before/after comparison. Accuracy measured on photos also used for training is not accepted as evidence.

## Reference materials

1. ChessAIThon WP2 – Competence Framework and Learning Outcomes (project working document, supplied by partners).
2. ChessAIThon official methodology: https://chessaithon.pixel-online.org/methodology.php
3. ChessAIThon scenario platform: https://chess-ai-thon.vercel.app/#scenarios
4. National Museums Scotland – Lewis chess pieces: https://www.nms.ac.uk/explore-our-collections/stories/scottish-history-and-archaeology/lewis-chess-pieces/
5. British Museum – The Lewis Chessmen collection: https://www.britishmuseum.org/collection/term/BIOG69713
6. Wikipedia – Game pieces of the Lewis chessmen hoard: https://en.wikipedia.org/wiki/Game_pieces_of_the_Lewis_chessmen_hoard
7. NTNU University Museum, Trondheim – Sea ivories: https://ntnu.edu/museum/sea-ivories
8. Teachable Machine (Google): https://teachablemachine.withgoogle.com/
9. G. Wölflein, O. Arandjelović, "Determining Chess Game State From an Image", J. Imaging 7 (2021) 94 – full-board recognition, for further reading: https://arxiv.org/abs/2104.14963
10. ChessBase – "The Mozart of Chess" (Carlsen in Wijk aan Zee 2004): https://en.chessbase.com/post/the-mozart-of-che-
11. Interdisciplinary – Treaty of Perth: https://en.wikipedia.org/wiki/Treaty_of_Perth · WWF Arctic, "Walruses: surprisingly sensitive": https://www.arcticwwf.org/the-circle/stories/walruses-surprisingly-sensitive/ · Bauhaus Kooperation, Bauhaus Chess Set (Model XVI): https://bauhauskooperation.de/en/knowledge/the-bauhaus/works/plastic-arts/bauhaus-chess-set-model-xvi

## Starting Kit

Starter files included in the accompanying Starting Kit:
- Lewis_Chessmen_Student_Handout (illustrated guide)
- Five photographs of Lewis pieces (photos_lewis/)
- Python scripts (scripts/: prepare_dataset.py, train_classifier.py, evaluate.py, predict.py, webcam_classify.py, common.py, requirements.txt)
- Empty folder structure data/raw and data/test
- Game files (game/: Carlsen_Ernst_2004.pgn, Carlsen_after_17c5.fen, fensCarlsenErnst.csv, Carlsen_Ernst_Viewer.html, key positions and material balance)
- Key_Positions_Diagrams.pdf
- Lewis_Vision_Worksheet
- Lewis_Vision_Group_Assessment_Rubric
- Python_Scripts_Guide (step-by-step instructions for installing and using the scripts)

### Full move score (SAN)

1. e4 c6 2. d4 d5 3. Nc3 dxe4 4. Nxe4 Bf5 5. Ng3 Bg6 6. h4 h6 7. Nf3 Nd7 8. h5 Bh7 9. Bd3 Bxd3 10. Qxd3 e6 11. Bf4 Ngf6 12. O-O-O Be7 13. Ne4 Qa5 14. Kb1 O-O 15. Nxf6+ Nxf6 16. Ne5 Rad8 17. Qe2 c5 18. Ng6 fxg6 19. Qxe6+ Kh8 20. hxg6 Ng8 21. Bxh6 gxh6 22. Rxh6+ Nxh6 23. Qxe7 Nf7 24. gxf7 Kg7 25. Rd3 Rd6 26. Rg3+ Rg6 27. Qe5+ Kxf7 28. Qf5+ Rf6 29. Qd7# 1–0

### Teacher note

The scripts were tested end to end on the five photographs of the kit. The five photos are a starting point, not a dataset: there is one photo per piece and no pawn, so groups must add their own photos of both styles. The first run needs internet access to download the pretrained network (about 10 MB); without it the scripts still run with --no-pretrained, but results are poor.

The Starting Kit can be downloaded from this LINK

