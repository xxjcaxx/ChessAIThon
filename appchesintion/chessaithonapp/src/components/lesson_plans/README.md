# Planes de Lección ChessAIThon - Documentación

Bienvenido a la documentación de planes de lección de ChessAIThon. Este directorio contiene todos los recursos necesarios para implementar 6 planes de lección interdisciplinarios que combinan ajedrez, inteligencia artificial y machine learning.

## 📂 Contenido del Directorio

### Archivo Principal de Configuración

- **`lesson.json`** - Archivo de configuración que define los 6 planes de lección
  - Contiene todos los títulos, descripciones, instrucciones y escenarios iniciales
  - Se carga automáticamente en la aplicación
  - Formato JSON validado

### Documentación de Referencia

#### Para Educadores

1. **`EDUCATORS_GUIDE.md`** ⭐ COMIENZA AQUÍ
   - Guía completa para profesores
   - Detalles de cada plan con ejemplos
   - Flujo recomendado de sesión (5-10 minutos de introducción, 25-40 de juego, 15-25 de reflexión)
   - Estrategias de diferenciación (principiantes vs avanzados)
   - Consejos para colaboración en grupos
   - Vinculación con currículo escolar
   - Opciones de evaluación
   - **Uso recomendado:** Leer completo antes de implementar cualquier plan

2. **`LESSON_PLANS_GUIDE.md`**
   - Tabla comparativa de todos los planes
   - Objetivos de aprendizaje por plan
   - Actividades core permitidas en plataforma
   - Notas pedagógicas
   - Metodología recomendada
   - Extensiones futuras
   - **Uso recomendado:** Consulta rápida entre sesiones

3. **`QUICK_REFERENCE.md`**
   - Resumen en una página
   - Selección rápida de planes
   - Tabla de referencia
   - Información de acceso
   - Troubleshooting básico
   - **Uso recomendado:** Referencia mientras se implementa una lección

#### Para Desarrolladores

4. **`LESSON_PLANS_SUMMARY.md`**
   - Adaptaciones realizadas de los planes originales
   - Descripción breve de cada plan
   - Notas técnicas de implementación
   - Referencias a documentos originales
   - **Uso recomendado:** Entender qué se cambió y por qué

## 📋 Los 6 Planes de Lección

### 1. 🎯 Opening up the Board (ID: 1)
**Análisis de Aperturas**
- Explora cómo la IA juega aperturas comunes
- Duración: 30-45 minutos
- Nivel: Básico
- Archivo: Configurado en `lesson.json`
- Ver detalles en: `EDUCATORS_GUIDE.md` (sección "1️⃣")

### 2. 🔄 Deciphering Checkmate (ID: 2)
**Decisiones en Posiciones Críticas**
- Analiza movimientos de IA en jaque mate
- Duración: 45-60 minutos
- Nivel: Intermedio
- Archivo: Configurado en `lesson.json`
- Ver detalles en: `EDUCATORS_GUIDE.md` (sección "2️⃣")

### 3. 💎 The Sacrifice (ID: 3)
**Sacrificios Tácticos (Fischer vs Byrne, 1956)**
- Analiza el famoso sacrificio de reina
- Duración: 45-60 minutos
- Nivel: Intermedio
- Archivo: Configurado en `lesson.json`
- Ver detalles en: `EDUCATORS_GUIDE.md` (sección "3️⃣")

### 4. 🤖 Machine Learning (ID: 4)
**Evaluación de Posiciones**
- Explora predicciones de probabilidad de ganancia
- Duración: 60-90 minutos
- Nivel: Avanzado
- Archivo: Configurado en `lesson.json`
- Ver detalles en: `EDUCATORS_GUIDE.md` (sección "4️⃣")

### 5. 📚 Deep Blue vs Kasparov (ID: 5)
**Arquitecturas de IA**
- Compara búsqueda clásica vs redes neuronales
- Duración: 60 minutos
- Nivel: Avanzado
- Archivo: Configurado en `lesson.json`
- Ver detalles en: `EDUCATORS_GUIDE.md` (sección "5️⃣")

### 6. 🏛️ Lewis Chessmen (ID: 6)
**Perspectiva Interdisciplinaria**
- Conecta historia medieval con AI moderno
- Duración: 45-60 minutos
- Nivel: Intermedio
- Archivo: Configurado en `lesson.json`
- Ver detalles en: `EDUCATORS_GUIDE.md` (sección "6️⃣")

## 🚀 Cómo Comenzar

### Para Educadores que Quieren Implementar un Plan

1. **Seleccione un plan** basado en:
   - Nivel de estudiantes (básico/intermedio/avanzado)
   - Tiempo disponible (30-90 minutos)
   - Interés temático (aperturas/táctica/historia/IA)
   
2. **Lea la guía correspondiente:**
   - `EDUCATORS_GUIDE.md` - Detalles completos
   - `QUICK_REFERENCE.md` - Resumen rápido

3. **Prepare la sesión:**
   - Lea la introducción del plan
   - Prepárese para explicar el contexto
   - Identifique preguntas guía

4. **Implemente en clase:**
   - Sigua el flujo de sesión recomendado
   - Use los escenarios iniciales proporcionados
   - Facilite la exploración de los estudiantes

5. **Evalúe:**
   - Use las rúbricas sugeridas en `EDUCATORS_GUIDE.md`
   - Recopile reflexiones de estudiantes
   - Exporte escenarios interesantes

### Para Desarrolladores que Quieren Entender la Estructura

1. **Revise el formato JSON:**
   ```bash
   cat lesson.json | python3 -m json.tool
   ```

2. **Comprenda el contexto:**
   - `LESSON_PLANS_SUMMARY.md` - Qué se cambió y por qué
   - Archivos originales (`WP3_C_Lesson_Plan_*.docx.md`)

3. **Extienda si es necesario:**
   - Agregue más escenarios a `startingScenarios`
   - Modifique instrucciones según necesidades
   - Mantenga validez JSON

## 📊 Características Principales

✅ **6 planes completos** - Listos para usar en clase
✅ **8 escenarios iniciales** - Posiciones FEN validadas
✅ **Totalmente documentado** - 4 guías de referencia
✅ **Adaptado a plataforma** - Solo actividades permitidas
✅ **Flexible** - 30 minutos a 90 minutos de duración
✅ **Colaborativo** - Diseñado para trabajo en grupos
✅ **Evaluable** - Incluye sugerencias de rúbricas

## 🎯 Actividades Permitidas en Plataforma

Todos los planes están diseñados para actividades que pueden hacerse completamente en ChessAIThon:

✅ Cargar escenarios (FEN o CSV)
✅ Jugar contra la IA
✅ Jugar entre usuarios
✅ Partidas cortas o completas
✅ Reflexionar sobre movimientos
✅ Analizar decisiones de IA
✅ Exportar nuevos escenarios

**Nota:** Actividades que requieren herramientas externas (Python, Jupyter, Docker, etc.) se han excluido y se marcan como "extensiones futuras".

## 📚 Recursos Incluidos

### Documentación (Creada)
- `README.md` - Este archivo
- `EDUCATORS_GUIDE.md` - Guía principal
- `LESSON_PLANS_GUIDE.md` - Tabla y referencia
- `QUICK_REFERENCE.md` - Resumen rápido
- `LESSON_PLANS_SUMMARY.md` - Contexto técnico

### Configuración
- `lesson.json` - Definición de los 6 planes

### Referencia (Originales)
- `WP3_C_Lesson_Plan_1.docx.md` - Aperturas (original)
- `WP3_C_Lesson_Plan_2.docx.md` - Jaque mate (original)
- `WP3_C_Lesson_Plan_3.docx.md` - Machine Learning (original)
- `WP3_C_Lesson_Plan_4.docx.md` - Deep Blue (original)
- `Lesson_Plan_Lewis_Chessmen_Vision.txt` - Lewis (original)
- `Lesson_Plan_Sacrifice_Game_of_the_Century.txt` - Sacrificio (original)

## 🔧 Validación

Todos los archivos han sido validados:
- ✅ JSON sintácticamente correcto
- ✅ Todos los FENs tienen 6 campos (válidos)
- ✅ Descripciones completas
- ✅ Instrucciones adaptadas a plataforma
- ✅ Documentación coherente

## 📞 Soporte

### Si tiene preguntas sobre:

**Implementación de un plan:**
→ Consulte `EDUCATORS_GUIDE.md`

**Comparación de planes:**
→ Consulte `LESSON_PLANS_GUIDE.md`

**Referencia rápida:**
→ Consulte `QUICK_REFERENCE.md`

**Contexto técnico:**
→ Consulte `LESSON_PLANS_SUMMARY.md`

**Validación de JSON:**
```bash
python3 -m json.tool lesson.json
```

## 🎓 Recomendaciones Pedagógicas

### Para Principiantes
- Comience con Plan 1 (Aperturas)
- Duración corta permite exploración rápida
- Base para entender cómo la IA juega

### Para Intermedio
- Planes 2, 3, 6 ofrecen buen balance
- Combinan teoría con práctica
- Permiten análisis más profundo

### Para Avanzado
- Planes 4, 5 requieren pensamiento crítico
- Conectan IA/ML con ajedrez
- Permiten comparaciones complejas

### Progresión Recomendada
```
Sesión 1: Plan 1 (Opening)
Sesión 2: Plan 2 (Checkmate)
Sesión 3: Plan 3 (Sacrifice)
Sesión 4: Plan 4 (ML)
Sesión 5: Plan 5 (Deep Blue)
Sesión 6: Plan 6 (Lewis Chessmen)
```

## ✨ Notas Especiales

- Los planes se cargan automáticamente desde `lesson.json`
- La aplicación usa los escenarios (FENs) directamente
- Se pueden agregar más escenarios editando `lesson.json`
- Los estudiantes pueden exportar nuevos escenarios
- La plataforma no requiere herramientas externas

## 📄 Licencia y Atribución

Basado en planes de lección WP3 del Proyecto ChessAIThon.

Adaptados para uso en la plataforma ChessAIThon.

Diciembre 2024

---

**¿Listo para comenzar?**
→ Lea `EDUCATORS_GUIDE.md` y seleccione un plan
→ O consulte `QUICK_REFERENCE.md` para elegir rápidamente

