## Introduction

A chess Knight has one of the most distinctive movement patterns on the board: it moves in an "L" shape and can jump over other pieces. This makes the Knight an ideal starting point for introducing students to algorithmic thinking because a simple chess rule can be translated directly into coordinates, conditions and repeated computational decisions.

In this lesson plan, students begin with a physical chessboard and manually investigate how a Knight can travel from a given starting square to a target square. They then represent the 8×8 board as a matrix in Python and encode the eight possible Knight movements as coordinate transformations.

Working in teams, students progressively move from human trial-and-error to a systematic search algorithm. Their final goal is not only to find a valid route, but to identify a shortest path in terms of number of legal Knight moves. By comparing different strategies, students discover why computers need structured search procedures and gain an intuitive introduction to graph search techniques used in Artificial Intelligence.

The challenge develops fundamental programming skills – variables, lists, matrices, functions, loops, Boolean conditions and debugging – while strengthening computational thinking, problem-solving, teamwork and algorithmic reasoning.

**Picture**

## Subjects

- ☒ Programming
- ☒ Artificial Intelligence
- ☐ Data Science
- ☒ Chess Theory

## Planning and organization

- ☐ Individual
- ☐ Peer (2 students)
- ☒ Small Groups (3–4 students)
- ☐ Entire Class Group

**Target audience:** VET students with basic knowledge of Python (variables, lists, conditions and loops). Previous advanced chess knowledge is not required; students only need to understand the Knight's movement before starting the coding activity.

**Students work in collaborative teams of 3 to 4 members.** Roles should rotate between milestones so that every student participates in both reasoning and coding:

1. **Chess Navigator:** uses the physical board, verifies Knight movement rules and proposes manual routes.
2. **Python Developer:** implements the board representation, legal-move function and search code.
3. **Algorithm Designer:** creates pseudocode, decides how positions are explored and helps improve the search strategy.
4. **QA / Debugging Tester:** creates test cases, checks edge positions and records errors, path lengths and improvements.

## Time

4 classroom sessions of approximately 60–90 minutes each. Optional homework may be used for code refinement, testing additional start/target positions and preparing the final presentation.

## Challenge description

In this scenario, Vocational Education and Training (VET) students are challenged to transform a concrete chess problem into a computational search problem. A Knight is placed on a starting square and must reach a target square in the minimum possible number of legal moves.

The activity begins without code. Students use a physical or printed chessboard and the corresponding scenario available on the ChessAIThon platform.

To explore the Knight's L-shaped movement, propose possible routes and discuss whether the first valid route they find is necessarily the shortest. The additional pieces included in the platform scenario are required to maintain a valid FEN representation; however, students should focus exclusively on the Knight and its movement towards the defined target square.

This creates the central programming question: **how can a computer systematically explore alternative Knight moves and guarantee a minimum-move solution?**

The final program receives a starting square and a target square and returns a shortest path and the number of moves required. Teams compare solutions according to correctness, robustness and efficiency. The emphasis is not on memorizing BFS terminology, but on understanding why systematic exploration, state tracking and avoiding repeated work are fundamental ideas in Artificial Intelligence and software engineering.

## Activities

The challenge is divided into four milestones that students complete as a team.

### Milestone 1: Human Search – How does the Knight reach the target?

- **Task A:** Using a physical or printed chessboard and the predefined ChessAIThon platform scenario, students explore the Knight's legal movements from the starting position. The teacher defines a target square, for example b1 → h8, and each team proposes at least two valid routes.
Students first investigate the challenge manually and then use the digital scenario to connect the chess problem with the technological environment of the ChessAIThon project.

<div style="width:800px">
<chess-board data-fen="1k6/8/8/8/8/8/8/RNBQKBNR w KQ - 0 1"></chess-board>
</div>


- **Task B:** Record each route as a sequence of chess coordinates (for example: b1 → c3 → d5 → e7). Count the number of moves.

- **The Big Question:** Is the first valid route necessarily the shortest? How could we prove that no shorter route exists?

- **Deliverable:** A short manual solution sheet containing routes, move counts and the team's initial strategy.

### Milestone 2: From Chessboard to Python – Representing legal moves

- **Task A:** Represent the chessboard as an 8×8 matrix or coordinate system. Decide how files/ranks map to row/column indices.

- **Task B:** Encode the eight possible Knight movements as coordinate offsets: (±2, ±1) and (±1, ±2).

- **Task C:** Create a function that receives one square and returns only the legal destination squares that remain inside the 8×8 board.

- **Testing focus:** Compare central squares with edge and corner squares. Explain why the number of possible moves changes.

- **Deliverable:** A Python script or Jupyter Notebook that correctly generates legal Knight moves.

### Milestone 3: Teach the Computer to Search – Finding the shortest path

- **Task A:** Write pseudocode for a search process that starts from one square and explores possible next positions.

- **Task B:** Implement a queue-based level-by-level exploration. Store visited squares so the algorithm does not repeatedly analyse the same position.

- **Task C:** Store the previous square for each visited position so the final route can be reconstructed when the target is found.

- **AI connection:** Discuss why exploring all positions at distance 1 before positions at distance 2 guarantees a minimum number of Knight moves on an unweighted board.

- **Deliverable:** A program that outputs the minimum number of moves and one corresponding shortest path.

### Milestone 4: Test, Compare and Optimize

- **Task A:** Run the program on multiple start/target pairs, including corners, nearby squares and distant squares.

- **Task B:** Compare the computer's path with the routes proposed manually in Milestone 1. Identify where human intuition was efficient or inefficient.

- **Task C:** Measure simple efficiency indicators such as number of visited squares or repeated computations. Explain why the visited set matters.

- **Optional extension:** Add obstacles, visualize the calculated route on an 8×8 board, allow the user to enter chess coordinates such as b1 and h8, or expose the algorithm through an API so that it can be integrated and tested within the ChessAIThon platform.

- **Final deliverable:** A live demonstration of the program and a brief team explanation of the algorithm, tests, errors found and improvements made.

## Learning Objectives

By completing this lesson plan, students connect chess logic with core programming and introductory Artificial Intelligence concepts across three dimensions:

**Knowledge** – Understand the chessboard as an 8×8 coordinate system and data structure; describe the Knight's legal movement as coordinate transformations; explain the concepts of state, legal action, search space, visited state and shortest path; understand at an intuitive level why breadth-first exploration guarantees a minimum-move solution in this unweighted search space.

**Skills** – Represent board positions using lists/matrices and tuples; write Python functions, loops and conditional statements; validate board boundaries; use a queue and a visited collection; reconstruct and display a path; design test cases; debug incorrect coordinates and control flow; compare algorithmic solutions using correctness and simple efficiency indicators.

**Competences** – Transform a real-world problem into a computational model; decompose a complex challenge into smaller programming tasks; reason algorithmically; collaborate in technical roles; communicate and justify design decisions; learn from failed attempts and systematically improve software solutions.

Students should finish the activity able to explain not only what their code does, but why their search strategy finds a shortest route and how this type of systematic exploration relates to decision-making problems in Artificial Intelligence.

## Assessment

Assessment should evaluate both the technical result and the reasoning process. A working program is important, but students must also demonstrate that they understand the representation, search logic, testing strategy and team decisions.

### 1. Manual Reasoning & Algorithm Design (20%)

- **Chess reasoning:** Routes proposed in Milestone 1 follow the Knight's movement rules and are clearly recorded.
- **Pseudocode / flow:** The team can explain how the search moves from the starting square to new positions and how repeated positions should be handled.

### 2. Python Implementation (35%)

- **Board and move representation:** Correct use of coordinates, lists/tuples and the eight Knight offsets.
- **Legal-move function:** Invalid coordinates are excluded and edge/corner cases are handled correctly.
- **Code quality:** Functions have clear responsibilities, names are understandable and the code is sufficiently documented.

### 3. Search Correctness, Testing & Efficiency (25%)

- **Shortest-path result:** The program returns the correct minimum move count for the teacher's test cases.
- **Path reconstruction:** The output provides a valid sequence of squares from start to target.
- **Testing and debugging:** The team demonstrates several test cases and can explain at least one error encountered and how it was corrected.
- **Efficiency reasoning:** Students explain the purpose of storing visited positions and avoiding unnecessary repeated exploration.

### 4. Live Demonstration, Oral Defense & Teamwork (20%)

- **Live test:** The teacher or another group provides a new start/target pair and the team runs the program to calculate and display a shortest Knight path.
- **ChessAIThon Platform Integration:** As an advanced implementation, the students' program can expose its decision-making logic through an API compatible with the ChessAIThon platform. This allows the developed solution to be connected to the platform at https://chess-ai-thon.vercel.app/#play and tested as an alternative AI implementation.
- **Technical defense:** Each team member explains one component of the solution, including board representation, legal Knight movement generation, search strategy and testing.
- **Collaboration:** Peer/self-assessment considers participation, role rotation, communication and knowledge sharing.

**Suggested grading breakdown:** 20% Algorithm Design · 35% Python Implementation · 25% Search/Testing/Efficiency · 20% Demonstration & Collaboration.

## Reference materials

- Official ChessAIThon documentation: https://xxjcaxx.github.io/ChessAIThon/docs/intro
- ChessAIThon Methodology – Chapter 1: Using Chess logic and problem solving strategies to teach logic, functions and implementation of coding.
- Python Tutorial – Data Structures: https://docs.python.org/3/tutorial/datastructures.html
- Python Standard Library – collections.deque (useful for queue-based BFS): https://docs.python.org/3/library/collections.html#collections.deque
- Optional teacher reference – Breadth-First Search as a graph traversal concept. The lesson should introduce this through the Knight challenge rather than requiring prior graph-theory knowledge.

## Starting Kit

**Materials:**
- Physical chessboards or printed 8×8 boards, one per team.
- Computer with Python 3, Jupyter Notebook or Google Colab.
- A worksheet with start/target coordinate challenges and space for manual routes.

**Suggested starter code:**

```python
knight_moves = [(2,1), (2,-1), (-2,1), (-2,-1), (1,2), (1,-2), (-1,2), (-1,-2)]
```

**Teacher-provided function skeletons:**
- `is_inside_board(row, col)`
- `legal_knight_moves(position)`
- `shortest_knight_path(start, target)`

**Suggested initial challenge:** b1 → h8. Students first solve it manually and later compare their route with the route returned by the program.

**Optional extension resources:** a board-visualization template and additional test pairs for teams that complete the core challenge early.

- Predefined Knight scenario
- ChessAIThon Play environment for optional API integration: https://chess-ai-thon.vercel.app/#play

