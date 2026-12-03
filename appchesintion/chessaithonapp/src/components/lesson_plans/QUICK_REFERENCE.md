# Quick Reference - Planes de Lección ChessAIThon

## 📋 Acceso Rápido a Información

### Archivos del Proyecto

```
/appchesintion/chessaithonapp/src/components/lesson_plans/
├── lesson.json                    ← Archivo de configuración (6 planes)
├── LESSON_PLANS_SUMMARY.md        ← Resumen ejecutivo
├── LESSON_PLANS_GUIDE.md          ← Tabla comparativa
├── EDUCATORS_GUIDE.md             ← Guía para educadores
└── QUICK_REFERENCE.md             ← Este archivo
```

## 🎯 Los 6 Planes de un Vistazo

| # | Plan | Tema | Tiempo | FENs | Nivel |
|---|------|------|--------|------|-------|
| 1 | Opening up the Board | Aperturas | 30-45m | 1 | Básico |
| 2 | Deciphering Checkmate | Jaque mate táctico | 45-60m | 2 | Intermedio |
| 3 | The Sacrifice | Sacrificios (Fischer) | 45-60m | 1 | Intermedio |
| 4 | Machine Learning | Evaluación de posiciones | 60-90m | 2 | Avanzado |
| 5 | Deep Blue vs Kasparov | Arquit. de IA | 60m | 1 | Avanzado |
| 6 | Lewis Chessmen | Interdisciplinario | 45-60m | 1 | Intermedio |

## 💡 Seleccionar un Plan

### Por Nivel de Dificultad
- **Principiantes:** Plan 1
- **Intermedio:** Planes 2, 3, 6
- **Avanzado:** Planes 4, 5

### Por Tiempo Disponible
- **30-45 min:** Plan 1
- **45-60 min:** Planes 2, 3, 6
- **60+ min:** Planes 4, 5

### Por Interés
- **Teoría de aperturas:** Plan 1
- **Táctica y jaque mate:** Plan 2
- **Historia del ajedrez:** Planes 3, 5, 6
- **Machine Learning:** Planes 4, 5

## 🔧 Usar un Plan en la Plataforma

### Paso 1: Cargar el Plan
```
La aplicación carga automáticamente los planes de lesson.json
Aparecen en la interfaz de usuario (UI)
```

### Paso 2: Seleccionar Escenarios
```
Cada plan incluye 1-2 escenarios iniciales en FEN
Estos se cargan automáticamente desde lesson.json
```

### Paso 3: Comenzar la Lección
1. Leer la descripción
2. Seguir las instrucciones
3. Cargar los escenarios iniciales
4. Jugar y explorar
5. Reflexionar y documentar

### Paso 4: Exportar Resultados
```
Exportar nuevas posiciones creadas
Usar para próximas sesiones o compartir
```

## 📝 Estructura de Cada Plan

```json
{
  "id": 1,
  "title": "Título del Plan",
  "description": "Descripción detallada con contexto",
  "instructions": "Instrucciones para actividades en plataforma",
  "startingScenarios": [
    {
      "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      "description": "Nombre del escenario"
    }
  ]
}
```

## 🎓 Actividades Permitidas (En Plataforma)

✅ Cargar FENs manualmente
✅ Cargar CSV con múltiples escenarios
✅ Jugar contra la IA
✅ Jugar contra otros usuarios
✅ Jugar partidas cortas (5-10 movimientos)
✅ Jugar partidas completas
✅ Reflexionar sobre movimientos
✅ Analizar decisiones de IA
✅ Documentar observaciones
✅ Exportar nuevos escenarios

## 🚫 No Permitidas (Requiere Externo)

❌ Entrenamientos ML (requiere Notebook)
❌ Conversión PGN→CSV (requiere Python)
❌ Análisis de datos estadísticos (requiere Pandas)
❌ Despliegue con Docker (requiere terminal)
❌ Análisis de logs del servidor (requiere Docker)

## 📚 Documentación

### LESSON_PLANS_SUMMARY.md
```
Contenido:
- Adaptaciones realizadas
- Descripción breve de cada plan
- Notas de implementación
- Referencias originales
```

### LESSON_PLANS_GUIDE.md
```
Contenido:
- Tabla comparativa de planes
- Objetivos de aprendizaje
- Actividades core
- Notas pedagógicas
- Estrategias de evaluación
```

### EDUCATORS_GUIDE.md
```
Contenido:
- Resumen ejecutivo
- Acceso a planes
- Detalles completos de cada plan
- Flujo recomendado de sesión
- Consejos para educadores
- Integración con currículo
- Opciones de evaluación
```

## 🎯 Flujo de Sesión Típica (60 min)

| Fase | Duración | Actividad |
|------|----------|-----------|
| Introducción | 10 min | Contexto y objetivos |
| Juego | 30 min | Cargar escenarios, jugar, explorar |
| Reflexión | 15 min | Análisis de observaciones |
| Cierre | 5 min | Resumen y exportación |

## 👥 Roles para Trabajo Colaborativo

**En grupos de 3-4 estudiantes:**
- **Estratega:** Decide movimientos
- **Observador:** Documenta comportamiento de IA
- **Registrador:** Mantiene notas
- **Presentador:** Explica hallazgos

Rotar roles entre sesiones.

## ✨ Validación

✅ Todos los 6 planes están presentes en lesson.json
✅ Todos los FENs son válidos (6 campos cada uno)
✅ Todas las descripciones e instrucciones están completas
✅ Documentación de apoyo generada
✅ JSON validado sintácticamente

## 🔗 Conexiones Interesantes

### Planes relacionados por tema:
- **Aperturas + Sacrificios:** Planes 1 + 3
- **Táctica + Deep Blue:** Planes 2 + 5
- **ML + Kasparov:** Planes 4 + 5
- **Historia + Juego:** Planes 3 + 5 + 6

### Progresión recomendada:
```
Día 1: Plan 1 (Opening)
Día 2: Plan 2 (Checkmate)
Día 3: Plan 3 (Sacrifice)
Día 4: Plan 4 (ML)
Día 5: Plan 5 (Deep Blue)
Día 6: Plan 6 (Lewis Chessmen)
```

## 📊 Estadísticas

- **Total de planes:** 6
- **Total de escenarios iniciales:** 8
- **Tiempo total (mínimo):** 265 minutos (4h 25m)
- **Tiempo total (máximo):** 425 minutos (7h 5m)
- **Profundidad media:** Intermedia

## 🆘 Troubleshooting

### Problema: JSON no carga
- Verificar sintaxis: `python3 -m json.tool lesson.json`
- Validar caracteres especiales

### Problema: FEN inválido
- Usar: `rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1` (válido)
- Debe tener exactamente 6 campos

### Problema: Escenarios no aparecen
- Limpiar caché de navegador
- Reiniciar aplicación
- Verificar que lesson.json está en la ruta correcta

## 📞 Soporte

Para preguntas sobre planes:
1. Consultar `EDUCATORS_GUIDE.md`
2. Revisar `LESSON_PLANS_GUIDE.md`
3. Contactar equipo ChessAIThon

## 📌 Notas Importantes

- Los planes se cargan automáticamente desde `lesson.json`
- Se requiere conexión a internet para imágenes (opcional)
- Los FENs se pueden copiar/pegar directamente en la plataforma
- Se recomiendan 2-3 estudiantes por grupo
- La plataforma exporta posiciones en CSV para reutilización

---

**Versión:** 1.0 | **Actualizado:** Diciembre 2024
**Ubicación:** `/appchesintion/chessaithonapp/src/components/lesson_plans/`

