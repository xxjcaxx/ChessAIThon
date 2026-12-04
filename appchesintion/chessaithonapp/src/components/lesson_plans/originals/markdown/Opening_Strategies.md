

## Introduction

This first lesson plan is, obviously, about the first scenario and one of the most important, the opening. There are many famous chess matches with exotic openings ([https\://www\.youtube.com/watch?v=R9tcG\_Mgdz8](https://www.youtube.com/watch?v=R9tcG_Mgdz8) ), but in this case we are looking for the best, and probably the most common openings.

For centuries, chess players have studied openings (the initial moves of a game) to secure early advantages. In modern computer chess, AIs evaluate these initial scenarios differently than humans. This lesson plan bridges human chess theory and Machine Learning by exploring how the ChessAIThon AI handles openings. Students will investigate popular chess openings used by the global chess community, analyze massive real-world play data using Python, and ultimately use their own chess intelligence to fine-tune the ChessAIThon AI. By the end of this challenge, students will have hands-on experience in the complete machine learning lifecycle: data collection, filtering, training, and model deployment

---


## Subjects

- ☒ Coding
- ☒ Artificial Intelligence
- ☒ Data Science
- ☒ Chess Theory

---

## Planning and organization

**Target Audience:** Students with basic prior knowledge of the ChessAIThon platform and basic Python programming.

- ☐ Individual
- ☐ Peer (2 students)
- ☒ Small Groups (3 – 4 students)
- ☐ Entire Class Group

Students will work in **collaborative groups of 3 to 4 members**. Working in teams mirrors real-world AI development. Within each group, students should assign specific (but rotating) roles to ensure everyone contributes:

- **Chess Strategist (Lead Researcher):** Directs the opening theory research and evaluates the quality of the AI's moves during testing.
- **Data Engineer (Python Specialist):** Leads the Python data cleaning and filtering phase on the Lichess CSV dataset.
- **ML Engineer (Notebook Operator):** Manages the ChessAIThon Jupyter Notebooks for dataset conversion and model fine-tuning.
- **DevOps / QA Tester:** Handles model weight configuration, Docker/Gradio deployment, and logs results during the testing phases

---

## Time

It will took 4 sessions in class and some time to research and code at home.

---

## Challenge description

In this scenario, **Vocational Education and Training (VET) students** focus on **auditing, analyzing, and optimizing chess opening play** within the ChessAIThon framework. Rather than dealing with a fully trained, static system, students interact with ChessAIThon's modular components—including the **Web platform**, the **Python libraries and training scripts**, and the **deployment application** to investigate and manipulate how the AI behaves during the critical first three moves of a game. The challenge begins with students researching traditional opening strategies and playing short games against the default AI. They observe that the engine uses a **Convolutional Neural Network (CNN)** to output policies and value predictions, which are then explored using **Monte Carlo Tree Search (MCTS)** and randomized via **Dirichlet Noise** and **Softmax decisions** to ensure gameplay variety. Students then download a community dataset in **CSV format**, write Python code to analyze and filter popular openings, convert their curated datasets into ChessAIThon's specific **77x8x8 Parquet format** using provided Jupyter Notebooks, and finally **fine-tune the CNN**. They conclude by deploying their customized model weights to observe how the AI’s opening playstyle has evolved.

---

## Activities

The challenge is divided into four milestones that students must complete as a team.

### Milestone 1: The AI Opening Auditing (Why does it play what it plays?)

- **Task A:** Research online and list the **top 5 chess openings** (e.g., Ruy Lopez, Sicilian Defense, Queen's Gambit) and why they are strategically viable for white or black.
- **Task B:** Play at least **5 games** against the original ChessAIThon AI (appchesintion frontend). Do not play full games—just play the first 5 moves.
- **The Big Question:** Does the AI always play the exact same opening? Why?
- **Technical Context:** Students must analyze how the ChessAIThon AI combines its CNN policy outputs with **Monte Carlo Tree Search (MCTS)**. They will explain how the engine introduces exploratory variety through **Dirichlet Noise** and **Softmax decisions** to avoid playing identical games every time and if it is working or the same opening is too strong in terms of probability to choose another random good opening.

<div style="width:800px">
<chess-board data-fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"></chess-board>
</div>

### Milestone 2: Big Data Analytics with Python

- **Task A:** Download a public dataset of chess games from Lichess in **CSV format**.
- **Task B:** In a Jupyter Notebook, write a Python script using pandas to:
  - Filter out and isolate the first 3 moves of every game.
  - Group the data to find the most common opening moves played by the online community.
  - Generate data visualizations (e.g., bar charts of opening frequencies, win-rates per opening).
- **Deliverable:** A clean Jupyter Notebook detailing the statistical reality of internet chess openings.
- **Notes**: This milestone 2 must be done with the help of the generative AI. Teachers must let the students use AI to code, but they have to explain the methodology and the final code.

### Milestone 3: Fine-Tuning the ChessAIThon AI

- **Task A (Human Data Generation):** Play several short mini-matches (up to the 3rd move) using the web platform, purposely playing the "best openings" you researched. Keep track of these states.
- **Task B (Data Transformation):** Use the ChessAIThon-provided helper notebooks to convert your custom opening records into the specialized **77x8x8 Parquet format** required by the CNN.
- **Task C (Training):** Load the fine-tuning Jupyter Notebook from the libraries/ directory. Use your newly generated Parquet dataset to fine-tune the CNN's weights, nudging its policy outputs to favor your target openings.

### Milestone 4: Battle of the Bots (Validation)

- **Task A:** Deploy your newly trained model weights using the modelDeploy/ scripts.
- **Task B:** Play against your newly customized AI\! Test if its opening preferences have changed compared to the original version. Does it now favor the openings you trained it on? Document the differences in its play style.

---

## Learning Objectives

By completing this chess openings lesson plan, students achieve the core learning outcomes established by the ChessAIThon Competence Framework, bridging theoretical computing with practical vocational application across three key dimensions.

- In terms of **knowledge**, students master how computers and humans represent and communicate chess positions using bitboards, FEN, and UCI, understand the structural differences between storage formats like CSV and Parquet, and comprehend the mathematical cooperation between a Convolutional Neural Network's policy-value predictions and Monte Carlo Tree Search (MCTS) exploration parameters.
- Their practical **skills** are developed as they program in Python to parse and clean raw community CSV datasets, utilize Jupyter Notebooks to convert custom game scenarios into a specialized representation, and execute machine learning scripts to fine-tune network weights for application deployment.
- Ultimately, students cultivate professional **competencies** in algorithmic auditing and critical thinking while collaborating in specialized technical roles (Data, ML, and DevOps) to systematically inject human tactical intelligence into a deployed, active AI model

---

## Assessment

An effective assessment methodology for this VET lesson plan should evaluate both technical execution and the collaborative engineering process. It is structured into **four core assessment instruments** mapped directly to the knowledge, skills, and competencies of the ChessAIThon framework:

### 1\. Formative Audit & Analytics Portfolio (Evaluating Knowledge & Python Skills)

This phase evaluates students' ability to analyze raw data and understand the AI's internal mechanisms before any code is modified.

- **The AI Audit Report (Milestone 1):** Students talk about AI behavior based on their observations playing the first 5 moves.
- **The Python Jupyter Notebook (Milestone 2):** Grading of the team's data science notebook. Evaluation criteria include:
  - Correct use of pandas to load and filter the raw Lichess CSV.
  - Accuracy of the statistical calculations (identifying top opening trends).
  - Clarity and formatting of data visualizations (bar charts, win rates).

### 2\. Machine Learning Pipeline Deliverables (Evaluating Technical Skills)

This instrument evaluates the students' capacity to correctly execute the technical pipeline in the ChessAIThon monorepo.

- **Data Conversion:** Successful execution of the transformation notebook to format their target opening dataset from raw moves into the required **77x8x8 tensor representation in Parquet format**.
- **Fine-Tuning Execution:** Verifiable run of the model training script. Assessment focuses on whether the student team successfully ran the training loop to alter the policy and value outputs.
- **Model Deployment:** Successful generation of the updated weights and local deployment.

### 3\. The "Battle of the Bots" Live Demonstration & Oral Defense (Evaluating Competencies)

A live demonstration and brief presentation where the group defends their engineering choices.

- **The "Play Test" Audit:** Teams showcase their deployed model. The instructor or a peer plays the first 3 moves against the custom AI. Students must demonstrate that their fine-tuning successfully shifted the AI's opening preferences (policy prioritization) compared to the default model's baseline performance. If it not works as intended there is not a problem, the most important think is how they do the showcase.
- **The Technical Defense:** Each team member must explain their specific role's contribution to the pipeline (e.g., how the Data Engineer handled the CSV filtering or how the DevOps engineer deployed the model using Gradio or Docker).

### 4\. Collaborative Peer & Self-Assessment Rubric (Evaluating Team Competence)

Because VET curriculum heavily emphasizes professional teamwork, students rate their peers and themselves on:

- **Role Fulfillment:** Did the Data Engineer, ML Specialist, DevOps Specialist, and Chess Strategist effectively execute their specialized duties?
- **Knowledge Transfer:** Did team members share technical insights so that everyone understood the complete end-to-end flow from bitboards to weights deployment?

### 5\. Suggested Grading Rubric Breakdown

- **20% \- AI Audit Report:** Conceptual understanding of CNN, MCTS, Dirichlet Noise, and Softmax.
- **30% \- Python Data Science Notebook:** Efficiency of CSV filtering, grouping, and visualization.
- **30% \- ML Pipeline & Deployment:** Proper generation of the 77x8x8 Parquet dataset, fine-tuning run, and successful deployment of weights.
- **20% \- Oral Presentation & Collaboration:** Clarity of defense, live demonstration, and peer-review feedback.

---

## Reference materials

- Official ChessAIThon documentation: [https\://xxjcaxx.github.io/ChessAIThon/docs/intro](https://xxjcaxx.github.io/ChessAIThon/docs/intro)
- Video of an exotic opening by Mike Basman: [https\://www\.youtube.com/watch?v=R9tcG\_Mgdz8](https://www.youtube.com/watch?v=R9tcG_Mgdz8)
- Understanding the Chess Openings (famous books about this specific topic) [https\://books.google.es/books/about/Understanding\_the\_Chess\_Openings.html?id=6ixQAgAACAAJ\&redir\_esc=y](https://books.google.es/books/about/Understanding_the_Chess_Openings.html?id=6ixQAgAACAAJ&redir_esc=y)
- Smithy's Opening Fundamentals (Online free course about openings) [https\://www\.chessable.com/smithys-opening-fundamentals/course/21302/](https://www.chessable.com/smithys-opening-fundamentals/course/21302/)
- Database of chess games filtered by 3 moves only: [https\://www\.chessgames.com/perl/chess.pl?yearcomp=exactly\&year=\&playercomp=either\&pid=\&player=\&pid2=\&player2=\&movescomp=le\&moves=3\&opening=\&eco=\&result](https://www.chessgames.com/perl/chess.pl?yearcomp=exactly&year=&playercomp=either&pid=&player=&pid2=&player2=&movescomp=le&moves=3&opening=&eco=&result)\=

---

## Starting Kit

- Opening Scenario at ChessAithon platform: [https\://chess-ai-thon.vercel.app/\#scenarios/rnbqkbnr%2Fpppppppp%2F8%2F8%2F8%2F8%2FPPPPPPPP%2FRNBQKBNR%20w%20KQkq%20-%200%201](https://chess-ai-thon.vercel.app/#scenarios/rnbqkbnr%2Fpppppppp%2F8%2F8%2F8%2F8%2FPPPPPPPP%2FRNBQKBNR%20w%20KQkq%20-%200%201)
- Notebook to convert scenarios to expected format: [https\://github.com/xxjcaxx/ChessAIThon/blob/master/training/convert\_students.ipynb](https://github.com/xxjcaxx/ChessAIThon/blob/master/training/convert_students.ipynb)
- Notebook to Train or fine tunning Chessmarro AI: [https\://github.com/xxjcaxx/ChessAIThon/blob/master/training/chessmarro20%20copy.ipynb](https://github.com/xxjcaxx/ChessAIThon/blob/master/training/chessmarro20%20copy.ipynb)
- Docker files to deploy ChessAIThon server in local server: https\://github.com/xxjcaxx/ChessAIThon/tree/master/modelDeploy

