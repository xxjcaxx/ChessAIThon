export const lessonPlans = [
    {
        "id": 1,
        "title": "Opening up the Board: Analyzing and Improving Chess AI Openings",
        "description": "This lesson plan focuses on chess openings—the critical first moves that set the tone for the entire game. For centuries, chess players have studied openings to secure early advantages. In modern computer chess, AIs evaluate these initial scenarios differently than humans. This lesson plan bridges human chess theory and Machine Learning by exploring how the ChessAIThon AI handles openings. Students will play short matches using different opening strategies and analyze the AI's move choices.",
        "instructions": "Play several short mini-matches (up to the 3rd move) using this platform, purposely playing the best openings you researched. Test the AI against different opening strategies and reflect on its move preferences. Keep track of interesting positions and exported scenarios.",
        "markdown": "originals/markdown/Opening_Strategies.md",
        "startingScenarios": [
            {"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "description": "Starting Position"}
        ]
    },
    {
        "id": 2,
        "title": "Deciphering Checkmate: Auditing AI Move Selection in Critical Positions",
        "description": "Checkmate is the ultimate goal in chess. The final moves are crucial—one imprecise move can turn victory into defeat. This lesson plan challenges students to play critical checkmate scenarios from famous games against the ChessAIThon AI. By comparing their own moves with the AI's choices, students develop an understanding of how the neural network evaluates positions and prioritizes moves in high-stakes tactical situations.",
        "instructions": "Load challenging checkmate scenarios into the platform and play against the AI. Test if the AI successfully finds checkmate sequences or gets trapped. Document positions where the AI performs unexpectedly well or poorly. Reflect on the differences between human intuition and AI decision-making in these critical moments. Export the scenarios that demonstrate interesting AI behavior.",
        "markdown": "originals/markdown/Endgame_Strategy.md",
        "startingScenarios": [
            {"fen": "6qn/p5kp/PpQ2rp1/2n1NbP1/1PP2P1P/B1P1P3/8/7K w - - 1 44", "description": "Checkmate Scenario 1"},
            {"fen": "4k3/3r3p/2ppB2P/bP3Qp1/5RP1/PP6/5B2/7K w - - 3 59", "description": "Checkmate Scenario 2"}
        ]
    },
    {
        "id": 3,
        "title": "The Sacrifice in Chess: Lessons from the Game of the Century",
        "description": "A sacrifice is not simply losing a piece—it is the voluntary surrender of material in exchange for something worth more: time, initiative, an exposed enemy king, or a calculated advantage. This lesson analyzes Fischer's brilliant queen sacrifice against Byrne in 1956, one of the most famous games in chess history. Students will play through the critical position and explore why this sacrifice was sound rather than a blunder.",
        "instructions": "Load the checkpoint position from the Game of the Century into the platform. Analyze the position and decide on your move strategy before making moves. Test different variations against the AI. Reflect on what makes a sacrifice sound: Does the AI recognize the compensation? How does its evaluation change as the combination unfolds? Export your analysis.",
        "markdown": "originals/markdown/Sacrifice_Game_of_the_Century.md",
        "startingScenarios": [
            {"fen": "r3r1k1/pp3pbp/1qp1b1p1/2B5/2BP4/Q1n2N2/P4PPP/3R1K1R w - - 4 18", "description": "Fischer vs Byrne - Critical Position (after 17...Be6!!)"}
        ]
    },
    {
        "id": 4,
        "title": "Machine Learning of ChessAIThon: Predicting Position Evaluation",
        "description": "This lesson introduces machine learning concepts through chess. Chess board states can be transformed into numerical features and used to predict the winning probability of a position. Students will explore how the ChessAIThon AI evaluates positions by playing through various scenarios and reflecting on the AI's value predictions for different board states.",
        "instructions": "Play through various chess positions on this platform, ranging from opening to endgame scenarios. After each move, reflect on the position's evaluation: Does the AI think it is winning or losing? Play the same position with different move sequences to see how the evaluation changes. Export scenarios that demonstrate interesting position evaluations. Keep track of positions where the AI's assessment seems surprisingly optimistic or pessimistic.",
        "markdown": "originals/markdown/Tactical_Elements.md",
        "startingScenarios": [
            {"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "description": "Starting Position"},
            {"fen": "r1bqkb1r/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", "description": "Sicilian Variation"}
        ]
    },
    {
        "id": 5,
        "title": "Deep Blue versus Garry Kasparov: AI Architectures in Chess",
        "description": "This lesson explores the legendary 1997 match between IBM's Deep Blue and World Champion Garry Kasparov—a pivotal moment when machines first defeated a reigning world champion. Deep Blue used brute-force search and specialized hardware, while modern chess AIs like ChessAIThon use neural networks. Students will investigate middle-game positions from this historic match and compare the moves of Kasparov, Deep Blue, and ChessAIThon to understand different AI philosophies.",
        "instructions": "Load middle-game positions from the Deep Blue vs Kasparov match into the platform. Play through these positions against the ChessAIThon AI. Reflect on how the AI evaluates these complex middle-game scenarios. Compare the AI's move choices with the historical moves played by Kasparov and Deep Blue. Focus on positions where tactical decisions were critical. Export scenarios that highlight differences in move selection between human intuition and AI analysis.",
        "markdown": "originals/markdown/Strategic_Analysis.md",
        "startingScenarios": [
            {"fen": "rnbqkb1r/pp1ppppp/5n2/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", "description": "Sicilian Defense - Typical Middle Game"}
        ]
    },
    {
        "id": 6,
        "title": "From the Lewis Chessmen to Neural Networks: AI and Chess Piece Recognition",
        "description": "This interdisciplinary lesson connects medieval history with modern AI through chess. The 12th-century Lewis Chessmen are unique in their artistic style, completely different from modern Staunton pieces. The lesson explores how AI systems trained on one visual style (Staunton) struggle with unfamiliar styles (Lewis)—a fundamental machine learning challenge called domain shift. Students will play chess scenarios while reflecting on how AI perceives and interprets the game.",
        "instructions": "Play various chess scenarios on this platform. As you play, think about how the AI recognizes piece positions and evaluates them. Reflect on how the AI might struggle if pieces looked completely different. Experiment with different positions and move sequences, paying attention to the AI's response. Consider what visual or positional features the AI might be using to make decisions. Export interesting positions and reflect on the AI's reasoning.",
        "markdown": "originals/markdown/Lewis_Chessmen_Vision.md",
        "startingScenarios": [
            {"fen": "3r1rk1/pp2bpp1/4pn1p/q1p1N2P/3P1B2/8/PPP1QPP1/1K1R3R w - - 0 18", "description": "Carlsen vs Ernst - Viking Game (after 17...c5)"}
        ]
    },
    {
        "id": 7,
        "title": "The Chemical Chessboard: Predicting Atomic 'Moves' through Chess Logic",
        "description": "Chess and chemistry both involve reasoning about a situation, its constraints and the consequences of possible actions. This lesson uses chess decision-making as an analogy for predicting electron configurations, ion formation and bonding; atoms do not literally move like chess pieces.",
        "instructions": "Open the starting position or the linked example position. Identify legal candidate moves, play different continuations on your own or against the AI, and consider the opponent's possible replies. Reflect on how examining options, constraints and consequences can also help explain a chemical decision. Export interesting resulting scenarios.",
        "markdown": "originals/markdown/Chemistry_Chessboard.md",
        "startingScenarios": [
            {"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "description": "Initial position for exploring legal moves"},
            {"fen": "rn2kb1r/p3qppp/5n2/1p2p1B1/2B1P3/1Q6/PPP2PPP/R3K2R w KQkq - 0 11", "description": "Example position linked in the lesson"}
        ]
    },
    {
        "id": 8,
        "title": "Code the Knight: Finding the Shortest Path",
        "description": "Explore the knight's L-shaped movement and the idea of searching for a shortest path. Compare different routes and consider why the first valid route is not necessarily the shortest.",
        "instructions": "Open the knight scenario and try to move the white knight from b1 to h8 in as few knight moves as possible. Play on your own and make legal black king moves between the knight moves. Restart and try another route, count the knight moves and compare the routes. The target is an exercise, not a chess victory condition. Export interesting resulting scenarios.",
        "markdown": "originals/markdown/Code_the_Knight.md",
        "startingScenarios": [
            {"fen": "1k6/8/8/8/8/8/8/RNBQKBNR w KQ - 0 1", "description": "Knight on b1, with h8 as the target"}
        ]
    },
    {
        "id": 9,
        "title": "Beyond the Famous Combination: Alternative Winning Plans in the Game of the Century",
        "description": "In Byrne versus Fischer, 1956, Black faces a critical decision after 17.Kf1. Explore alternatives to Fischer's famous queen-sacrifice combination and test whether they withstand White's strongest replies.",
        "instructions": "Open the position after 17.Kf1 and consider at least two moves for Black, including one other than 17...Be6. Play each continuation on your own or against the AI, testing plausible replies for White. Compare your findings with the historical 17...Be6 18.Bxb6 Bxc4+ and reflect on which plans remain convincing. Do not assume an untested alternative wins. Export useful resulting scenarios.",
        "markdown": "originals/markdown/Fischer_Alternative_Winning_Plans.md",
        "startingScenarios": [
            {"fen": "r3r1k1/pp3pbp/1qp3p1/2B5/2BP2b1/Q1n2N2/P4PPP/3R1K1R b - - 3 17", "description": "Byrne vs Fischer, after 17.Kf1: Black to move"}
        ]
    },
    {
        "id": 10,
        "title": "Different Moves, Same Goal: Reimagining Morphy's Opera Game",
        "description": "In Morphy's 1858 Opera Game, White has active pieces and attacking prospects after 8...c6. Explore alternative plans rather than simply repeating Morphy's historical continuation.",
        "instructions": "Open the position after 8...c6 and choose at least two candidate moves for White, including one other than 9.Bg5. Play each variation on your own or against the AI and test plausible replies for Black. Compare the resulting positions with Morphy's 9.Bg5, reflecting on piece activity, king safety and threats. A plausible plan is not necessarily a forced win. Export useful resulting scenarios.",
        "markdown": "originals/markdown/Morphy_Opera_Game.md",
        "startingScenarios": [
            {"fen": "rn2kb1r/pp2qppp/2p2n2/4p3/2B1P3/1QN5/PPP2PPP/R1B1K2R w KQkq - 0 9", "description": "Morphy's Opera Game, after 8...c6: White to move"}
        ]
    },
    {
        "id": 11,
        "title": "Chess in Motion: Exploring Speed, Time and Reaction",
        "description": "This lesson connects chess moves with the physics of distance, time, average speed and reaction time, using positions inspired by the 1972 Fischer-Spassky match. It asks whether moving a piece faster necessarily leads to a better decision.",
        "instructions": "Open the linked position and play continuations on your own or against the AI. Compare moves by different pieces, noting their starting and destination squares, and reflect on their consequences. Consider the difference between the speed of physically moving a piece, the time spent choosing a move and the quality of that decision. Export interesting resulting scenarios.",
        "markdown": "originals/markdown/Physics_Motion.md",
        "startingScenarios": [
            {"fen": "1r3n1k/r3q1p1/p3p2p/2p1P3/2Bp1P2/1P5Q/P5PP/2R2RK1 b - - 0 25", "description": "Position linked in the physics lesson: Black to move"}
        ]
    }
]