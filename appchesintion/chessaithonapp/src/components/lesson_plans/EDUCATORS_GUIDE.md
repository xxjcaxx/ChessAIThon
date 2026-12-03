# Guía de Uso de Planes de Lección para Educadores

## Resumen Ejecutivo

La plataforma ChessAIThon incluye 6 planes de lección integrados que enseñan conceptos de ajedrez, inteligencia artificial y machine learning a través del juego. Los planes están adaptados específicamente para actividades que pueden realizarse completamente dentro de la plataforma.

## Cómo Acceder a los Planes de Lección

Los planes de lección se definen en:
```
/appchesintion/chessaithonapp/src/components/lesson_plans/lesson.json
```

La aplicación carga automáticamente estos planes para mostrarlos a los estudiantes en la interfaz de usuario.

## Estructura de Cada Plan

```json
{
    "id": número identificador,
    "title": "Título del Plan",
    "description": "Descripción detallada del contenido y objetivos",
    "instructions": "Instrucciones específicas para actividades en plataforma",
    "startingScenarios": [
        {
            "fen": "notación FEN de la posición",
            "description": "descripción de la posición"
        }
    ]
}
```

## Planes Disponibles

### 1️⃣ Opening up the Board (ID: 1)
**Duración:** 30-45 minutos

**Concepto clave:** Las aperturas establecen el tono del juego

**Qué harán los estudiantes:**
1. Jugar partidas cortas (hasta movimiento 3) contra la IA
2. Probar diferentes estrategias de apertura
3. Observar si la IA juega siempre igual o varía
4. Reflexionar sobre los patrones de apertura

**Resultados esperados:**
- Comprensión de por qué las aperturas son importantes
- Observación de que la IA tiene preferencias de movimiento
- Capacidad de identificar patrones en el juego de la IA

**Preguntas guía:**
- ¿Juega la IA siempre la misma apertura?
- ¿Cómo cambian los movimientos si jugamos movimientos poco comunes?
- ¿Podemos predecir el siguiente movimiento de la IA?

---

### 2️⃣ Deciphering Checkmate (ID: 2)
**Duración:** 45-60 minutos

**Concepto clave:** La precisión es crítica en posiciones ganadoras

**Qué harán los estudiantes:**
1. Cargar 2 escenarios de jaque mate desafiantes
2. Jugar contra la IA desde estas posiciones
3. Documentar cuándo la IA encuentra el jaque mate
4. Comparar sus movimientos con los de la IA
5. Reflexionar sobre decisiones humanas vs IA

**Resultados esperados:**
- Comprensión de patrones de jaque mate
- Evaluación crítica del desempeño de la IA en situaciones tácticas
- Reconocimiento de diferencias entre intuición humana y cálculo de IA

**Preguntas guía:**
- ¿Encuentra la IA el jaque mate en X movimientos?
- ¿A qué se parece cuando la IA no ve el jaque mate?
- ¿Qué hace diferente a la IA de un jugador humano?

---

### 3️⃣ The Sacrifice (ID: 3)
**Duración:** 45-60 minutos

**Concepto clave:** A veces perder material es una inversión ganadora

**Qué harán los estudiantes:**
1. Cargar la posición histórica de Fischer vs Byrne
2. Analizar el famoso sacrificio de reina (17...Be6!!)
3. Jugar diferentes variaciones contra la IA
4. Reflexionar sobre si la IA comprende el sacrificio

**Resultados esperados:**
- Comprensión del concepto de sacrificio en ajedrez
- Capacidad de evaluar compensación material vs no-material
- Insight sobre cómo la IA evalúa posiciones complejas

**Preguntas guía:**
- ¿Por qué es bueno este sacrificio?
- ¿Comprende la IA que es una buena inversión?
- ¿Cómo cambia la evaluación a medida que se despliega la combinación?

---

### 4️⃣ Machine Learning of ChessAIThon (ID: 4)
**Duración:** 60-90 minutos

**Concepto clave:** Los modelos ML predicen continuamente la probabilidad de ganar

**Qué harán los estudiantes:**
1. Jugar desde diferentes posiciones (apertura, mediojuego, etc.)
2. Reflexionar sobre cómo la IA evalúa cada posición
3. Comparar evaluaciones de posiciones similares
4. Identificar cuándo la IA es optimista o pesimista

**Resultados esperados:**
- Comprensión de que la IA usa predicciones continuas de valor
- Capacidad de identificar posiciones evaluadas sorprendentemente
- Insight sobre características que la IA considera importantes

**Preguntas guía:**
- ¿Es esta posición ganadora o perdedora según la IA?
- ¿Cómo cambia la evaluación con diferentes movimientos?
- ¿Cuándo se equivoca la evaluación de la IA?

---

### 5️⃣ Deep Blue versus Garry Kasparov (ID: 5)
**Duración:** 60 minutos

**Concepto clave:** Existen diferentes filosofías para crear IA de ajedrez

**Qué harán los estudiantes:**
1. Cargar posiciones históricas del match de 1997
2. Jugar desde estas posiciones contra la IA
3. Comparar decisiones de Kasparov, Deep Blue y ChessAIThon
4. Reflexionar sobre ventajas de cada enfoque

**Resultados esperados:**
- Comprensión de Deep Blue (búsqueda bruta) vs redes neuronales
- Capacidad de comparar estilos de juego diferentes
- Insight sobre evolución de IA en ajedrez

**Preguntas guía:**
- ¿Cómo atacaría Deep Blue esta posición?
- ¿Cómo la atacaría ChessAIThon?
- ¿Cuál es más parecido al estilo de Kasparov?

---

### 6️⃣ From the Lewis Chessmen to Neural Networks (ID: 6)
**Duración:** 45-60 minutos

**Concepto clave:** El sesgo de entrenamiento afecta a la IA en muchas formas

**Qué harán los estudiantes:**
1. Jugar posiciones variadas
2. Reflexionar sobre cómo la IA "ve" las piezas y posiciones
3. Considerar cómo cambiaría si percibiera piezas diferentes
4. Explorar el concepto de "domain shift" en IA

**Resultados esperados:**
- Comprensión de que la IA tiene sesgos de entrenamiento
- Capacidad de identificar características posicionales que usa la IA
- Insight sobre cómo el contexto afecta a la IA

**Preguntas guía:**
- ¿Qué características de posición cree que la IA mira?
- ¿Cambiaría si las piezas se vieran diferentes?
- ¿Es importante la forma de las piezas o solo la posición?

---

## Flujo de una Sesión Típica

### Fase 1: Introducción (5-10 min)
- Presentar el concepto del plan de lección
- Dar contexto histórico/teórico si aplica
- Explicar las actividades a realizar

### Fase 2: Juego y Exploración (25-40 min)
- Estudiantes cargan escenarios iniciales
- Juegan contra la IA o entre ellos
- Experimentan con variaciones
- Toman notas de observaciones

### Fase 3: Reflexión y Análisis (15-25 min)
- Discusión grupal sobre lo observado
- Análisis de comportamiento de la IA
- Respuesta a preguntas guía
- Comparación de observaciones

### Fase 4: Síntesis y Cierre (5-10 min)
- Resumen de aprendizajes
- Sugerencias para exploración futura
- Exportación de escenarios interesantes para próximas sesiones

## Consejos para Educadores

### Diferenciación

**Para estudiantes principiantes:**
- Usar escenarios más simples
- Hacer menos énfasis en análisis táctico profundo
- Enfocarse en observación de patrones

**Para estudiantes avanzados:**
- Usar escenarios más complejos
- Pedir análisis más profundo de movimientos
- Desafiarlos a predecir movimientos de la IA

### Colaboración

Asignar roles dentro de grupos:
- **Estratega:** Decide movimientos
- **Observador:** Documenta comportamiento de IA
- **Registrador:** Mantiene notas
- **Presentador:** Explica hallazgos

Rotar roles entre sesiones para garantizar participación total.

### Vinculación con Currículo

| Plan | Conexión Matemática | Conexión Histórica | Conexión Programación |
|---|---|---|---|
| 1 | Probabilidad y patrones | Teoría moderna de aperturas | Algoritmos de búsqueda |
| 2 | Combinatoria | Historia de partidas famosas | Búsqueda de profundidad |
| 3 | Teoría de juegos | Partidas clásicas | Evaluación de posiciones |
| 4 | Regresión y predicción | Evolución del ajedrez | Machine learning básico |
| 5 | Búsqueda y optimización | Hito de IA vs humanos (1997) | Arquitecturas de IA |
| 6 | Clasificación | Medieval + historia del ajedrez | Transfer learning |

## Exportación de Escenarios

Después de cada sesión, los estudiantes pueden exportar:
- Nuevas posiciones interesantes descubiertas
- Partidas completas jugadas
- Variaciones analizadas

Estos escenarios pueden cargarse en sesiones futuras para:
- Comparar con otros grupos
- Continuar análisis
- Crear problemas para otros estudiantes

## Integración con Otros Componentes

La plataforma también incluye:
- **Notebooks Python:** Para análisis cuantitativos (Plan 1, 4, 5 pueden extenderse)
- **Docker Deployment:** Para experimentar con versiones modificadas de la IA
- **CSV Import:** Para cargar múltiples escenarios a la vez

Consulte la documentación oficial de ChessAIThon para detalles.

## Evaluación

### Opciones de Evaluación Formativa
- Observación durante juego
- Calidad de reflexiones escritas
- Participación en discusiones
- Precisión de predicciones sobre movimientos de IA

### Opciones de Evaluación Sumativa
- Reporte escrito de análisis
- Presentación de hallazgos
- Rúbrica de comprensión conceptual
- Portfolio de escenarios exportados

## Próximos Pasos

1. **Crear cuenta de profesor** en la plataforma
2. **Seleccionar plan(es)** basado en objetivos y tiempo disponible
3. **Preparar lección** con ejemplos y preguntas guía
4. **Realizar sesión** siguiendo el flujo recomendado
5. **Evaluar** basado en métodos elegidos
6. **Iterar** basado en feedback de estudiantes

## Contacto y Apoyo

Para preguntas sobre planes de lección:
- Consultar documentación en: `LESSON_PLANS_SUMMARY.md` y `LESSON_PLANS_GUIDE.md`
- Revisar archivos originales en el directorio de planes
- Contactar al equipo de ChessAIThon para soporte técnico

---

**Versión:** 1.0
**Fecha:** Diciembre 2024
**Basado en:** Planes de lección WP3 de ChessAIThon

