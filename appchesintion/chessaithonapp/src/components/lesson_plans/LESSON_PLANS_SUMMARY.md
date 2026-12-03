# Lesson Plans Summary - ChessAIThon Platform

Este documento resume los planes de lección extraídos de los documentos de referencia y adaptados para la plataforma ChessAIThon.

## Adaptaciones Realizadas

Los planes de lección originales incluían actividades complejas que requieren herramientas externas (Python, Jupyter Notebooks, scripts de entrenamiento, Docker, etc.). Para adaptarlos a la plataforma ChessAIThon, se han filtrado y resumido las actividades a solo aquellas que pueden realizarse directamente en la plataforma:

✅ **Permitidas en la plataforma:**
- Cargar escenarios (FENs) manualmente o mediante CSV
- Jugar partidas contra la IA
- Jugar contra otros usuarios
- Reflexionar sobre las jugadas
- Exportar nuevos escenarios creados
- Analizar el comportamiento de la IA

❌ **Excluidas (requieren herramientas externas):**
- Análisis de datos con Python/pandas
- Entrenamientos de modelos ML
- Conversión de formatos (PGN a CSV, Parquet, etc.)
- Despliegue con Docker
- Análisis de logs del servidor
- Colección de fotografías y clasificación de imágenes
- Manipulación de scripts de entrenamiento

## Planes de Lección Incluidos

### 1. Opening up the Board: Analyzing and Improving Chess AI Openings
- **ID:** 1
- **Enfoque:** Análisis de las aperturas y cómo la IA las juega
- **Escenario inicial:** Posición de inicio
- **Actividades en plataforma:** Jugar partidas cortas (hasta el movimiento 3), comparar estrategias de apertura, analizar las preferencias de movimiento de la IA
- **Reflexión:** ¿La IA juega siempre las mismas aperturas? ¿Reconoce variaciones?

### 2. Deciphering Checkmate: Auditing AI Move Selection in Critical Positions
- **ID:** 2
- **Enfoque:** Análisis de posiciones de jaque mate críticas
- **Escenarios iniciales:** 2 posiciones de jaque mate desafiantes
- **Actividades en plataforma:** Jugar posiciones de jaque mate, comparar movimientos propios con los de la IA, documentar comportamientos inesperados
- **Reflexión:** ¿Encuentra la IA el jaque mate? ¿Cómo difiere de la intuición humana?

### 3. The Sacrifice in Chess: Lessons from the Game of the Century
- **ID:** 3
- **Enfoque:** Análisis de sacrificios en la partida histórica Fischer vs Byrne (1956)
- **Escenario inicial:** Posición crítica con el famoso sacrificio de reina (17...Be6!!)
- **Actividades en plataforma:** Analizar la posición, jugar variaciones diferentes, reflexionar sobre el sacrificio
- **Reflexión:** ¿Comprende la IA que el sacrificio es sólido? ¿Cómo cambia su evaluación?

### 4. Machine Learning of ChessAIThon: Predicting Position Evaluation
- **ID:** 4
- **Enfoque:** Exploración de cómo la IA evalúa posiciones
- **Escenarios iniciales:** Posición de inicio y variante de la Siciliana
- **Actividades en plataforma:** Jugar diversas posiciones, reflexionar sobre la evaluación de cada una, comparar evaluaciones de posiciones similares
- **Reflexión:** ¿Cómo evalúa la IA las posiciones? ¿Cuándo es optimista o pesimista?

### 5. Deep Blue versus Garry Kasparov: AI Architectures in Chess
- **ID:** 5
- **Enfoque:** Comparación entre la IA clásica (Deep Blue) y las redes neuronales modernas
- **Escenario inicial:** Posición típica de mediojuego de la Siciliana
- **Actividades en plataforma:** Cargar posiciones históricas del match de 1997, jugar contra la IA, comparar movimientos
- **Reflexión:** ¿Cómo difieren los movimientos de Kasparov, Deep Blue y ChessAIThon?

### 6. From the Lewis Chessmen to Neural Networks: AI and Chess Piece Recognition
- **ID:** 6
- **Enfoque:** Exploración interdisciplinaria de cómo la IA perceive el ajedrez, conexión con historia medieval
- **Escenario inicial:** Partida del "Juego Viking" (Carlsen vs Ernst, 2004)
- **Actividades en plataforma:** Jugar diversas posiciones, reflexionar sobre cómo la IA las interpreta
- **Reflexión:** ¿Qué características posicionales utiliza la IA? ¿Cómo cambiaría si percibiera piezas de estilo diferente?

## Estructura del JSON

Cada lección en `lesson.json` contiene:

```json
{
    "id": número,
    "title": "título de la lección",
    "description": "descripción detallada del enfoque y contexto",
    "instructions": "instrucciones específicas para actividades en plataforma",
    "startingScenarios": [
        {
            "fen": "notación FEN",
            "description": "descripción del escenario"
        }
    ]
}
```

## Notas de Implementación

1. **Flexibilidad:** Los planes de lección pueden extenderse con análisis externes (Python, notebooks) si se desea profundizar más allá de la plataforma.

2. **Rolación de roles:** Se recomienda que los grupos roten roles entre sesiones para garantizar que todos los estudiantes comprendan la perspectiva completa.

3. **Exportación de escenarios:** La plataforma permite exportar nuevas posiciones creadas durante las partidas para reutilizarlas en futuras sesiones.

4. **Evaluación:** La evaluación se puede realizar mediante:
   - Observación durante el juego
   - Análisis de reflexiones escritas
   - Calidad de las posiciones exportadas
   - Comprensión demostrada del comportamiento de la IA

## Referencias Originales

- **WP3_C_Lesson_Plan_1.docx.md:** Plan sobre aperturas y entrenamiento de IA
- **WP3_C_Lesson_Plan_2.docx.md:** Plan sobre análisis de posiciones de jaque mate
- **WP3_C_Lesson_Plan_3.docx.md:** Plan sobre aprendizaje automático y predicción de evaluaciones
- **WP3_C_Lesson_Plan_4.docx.md:** Plan sobre Deep Blue vs Kasparov
- **Lesson_Plan_Lewis_Chessmen_Vision.txt:** Plan sobre reconocimiento de piezas de ajedrez
- **Lesson_Plan_Sacrifice_Game_of_the_Century.txt:** Plan sobre sacrificios en ajedrez

