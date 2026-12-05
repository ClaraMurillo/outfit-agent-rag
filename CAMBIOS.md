# Registro de cambios y problemas resueltos (Segunda iteración)

En este documento dejamos asentados los problemas que encontramos al revisar y correr la primera versión del repositorio, qué cambiamos en cada archivo y por qué tomamos esas decisiones.

## 1. Dependencias incompletas y entorno sin versiones fijas

**Qué pasaba:**
En `requirements.txt` figuraban los nombres sueltos de los paquetes sin versión, y además faltaba `langchain-huggingface` (que se importaba en `tools.py`). Al probar desde un entorno virtual limpio fallaba la importación, y hasta en el propio `README.md` había quedado un `pip install` extra aparte del `requirements.txt`. Tampoco había un archivo `.env.example` para configurar el modelo de Ollama sin tocar el código.

**Qué hicimos y por qué:**
Armamos un entorno limpio con Python 3.12, instalamos todas las dependencias necesarias y exportamos las versiones exactas en `requirements.txt`, como pide la consigna en la parte de entrega reproducible. Sumamos `.python-version` y `.env.example` para que cualquiera del grupo o de la cátedra pueda cambiar `OLLAMA_MODEL` (por ejemplo usar `qwen2.5:1.5b` o `qwen2.5:3b` en una notebook con 8 GB de RAM en vez de `qwen2.5:latest`) sin modificar `agent.py`.

## 2. Creación del índice de Chroma al importar `tools.py` y duplicación de chunks

**Qué pasaba:**
En la versión anterior, `tools.py` ejecutaba `retriever = inicializar_rag()` apenas se importaba el módulo. Eso traía dos errores: si alguien importaba `tools` antes de haber corrido `init_db.py`, el programa se caía porque todavía no existía `data/guias_estilo.txt`; y cada vez que se levantaba la app o el script de evaluación, `Chroma.from_documents` volvía a insertar los mismos fragmentos sobre `./data/chroma_db`, duplicando resultados.

**Qué hicimos y por qué:**
Pasamos toda la construcción de las colecciones de ChromaDB a `init_db.py`, borrando `data/chroma_db` antes de indexar para que correr `python init_db.py` sea idempotente. En `tools.py` dejamos funciones con carga diferida (`lru_cache`) que solo abren las colecciones ya creadas y avisan con un error claro si falta correr `init_db.py`.

## 3. IDs de productos metidos adentro de la guía de texto y catálogo muy chico

**Qué pasaba:**
`init_db.py` cargaba solo 6 filas en SQLite y un texto de 6 renglones donde los códigos (`S-001`, `V-001`, `C-001`) estaban escritos a mano dentro de los consejos de estilo. Por culpa de eso no había una búsqueda real de fichas de producto (como pide el punto 2 del Tema 2), no se podían citar fuentes identificables y para talle `L` solo existía `S-001` con stock 0, sin ninguna otra opción de saco en `L` para ofrecer como alternativa.

**Qué hicimos y por qué:**
Separamos el corpus en dos colecciones dentro de ChromaDB usando el mismo modelo `all-MiniLM-L6-v2` con distancia coseno:
- `guias_estilo`: 8 guías temáticas numeradas (`GUIA-01` a `GUIA-08`) sin códigos de inventario pegados adentro, para que el agente pueda respaldar sus consejos y citar la fuente real.
- `fichas_productos`: 16 productos (sacos, camisas, pantalones, vestidos, zapatos y corbata) con descripción de corte, material, temporada y ocasiones.

En paralelo ampliamos la tabla `inventario` de SQLite a 58 variantes por talle (`S` a `XXL`), conservando los casos originales (`S-001` disponible en `M` a $150 y agotado en `L`; `V-001` en `S` a $200) y sumando alternativas viables en `L` (como `S-003` a $175 y `S-005` a $130) para que el agente pueda resolver reemplazos reales cuando un producto no tiene stock.

## 4. Recomendaciones absurdas cuando no había evidencia en el RAG (Caso 3: ir a esquiar)

**Qué pasaba:**
En `resultados_evaluacion.json` de la primera entrega, cuando el usuario pedía ropa para ir a esquiar a la nieve, el retriever devolvía igual los 2 fragmentos menos lejanos (de casamientos y cócteles) y el modelo terminaba recomendando el saco `S-001` y la camisa `C-001` para esquiar.

**Qué hicimos y por qué:**
Medimos los puntajes reales de similitud coseno que devuelve `all-MiniLM-L6-v2` sobre nuestras consultas en español. Vimos que, al ser un modelo entrenado principalmente en inglés, dos oraciones cualesquiera en español ya tienen una similitud base alta: las consultas fuera de tema (esquí, fútbol, cocina) llegaban hasta `0.469`, mientras que las consultas válidas de eventos empezaban en `0.521`. Con ese dato calibramos `RAG_MIN_SIMILARITY=0.50` y además agregamos detección de actividades fuera de catálogo en el enrutamiento del grafo. Si no hay respaldo suficiente, el flujo corta antes de consultar SQLite e informa que no trabaja ese rubro.

## 5. Respuesta sin pedir datos obligatorios (Caso 2: dato faltante)

**Qué pasaba:**
Ante la entrada *"Tengo una fiesta el sábado, ¿qué me recomendás?"*, el loop ReAct anterior llamaba a `buscar_estilo` y listaba todas las prendas de todos los eventos posibles en lugar de frenar y preguntar de qué tipo de fiesta se trataba, qué talle usaba y qué presupuesto tenía.

**Qué hicimos y por qué:**
Reemplazamos el loop ReAct libre de dos nodos por un grafo de estados en LangGraph (`agent.py`). Cuando el usuario todavía no definió tipo de evento concreto, prenda buscada, talle o presupuesto, la arista condicional deriva al nodo `pedir_datos`, que pregunta únicamente lo que falta sin tocar el inventario ni sugerir códigos de catálogo. Tomamos esta decisión siguiendo lo visto en la Clase 6 sobre la escala de agencia: cuando las validaciones de negocio son fijas y se usa un LLM local chico, un flujo controlado en LangGraph es mucho más predecible que dejar que el modelo decida todo el camino solo.

## 6. Memoria conversacional entre turnos y alucinación de campos en modelos chicos

**Qué pasaba:**
El estado anterior solo guardaba la lista cruda de `messages` sin `checkpointer` ni un diccionario de preferencias acumuladas. Además, al probar diálogos de varios turnos con `qwen2.5:1.5b` (por ejemplo pedir *"mostrame otra alternativa distinta"* en un segundo turno), detectamos que `with_structured_output` a veces rellenaba por su cuenta un color (`bordo`) o una prenda propia (`"sí"`) que el usuario nunca había escrito, rompiendo el filtro del turno siguiente.

**Qué hicimos y por qué:**
Compilamos el grafo con `InMemorySaver` para mantener el estado por `thread_id`, guardando `preferencias`, `prendas_propias` y una lista de `excluidos` (para no repetir el mismo producto cuando piden otra opción). Para evitar que un modelo chico invente restricciones en mensajes cortos, combinamos la extracción con reglas deterministas sobre el texto del turno actual de modo que colores, talles, montos y prendas propias solo se actualicen si realmente aparecen mencionados.

## 7. Distinción de prendas propias, citas y diagnóstico de bloqueos

**Qué pasaba:**
En el Caso 1 original el usuario aclaraba *"ya tengo un pantalón negro"*, pero la respuesta final solo hablaba del saco `S-001` sin distinguir qué era propio y qué era compra, ni citar ninguna guía. Por otro lado, cuando fallaba el presupuesto en un color puntual (como pedir un vestido negro con $100), hacía falta identificar el bloqueo sobre esa prenda (`V-001` a $200) y verificar que el LLM no inventara precios ni talles inexistentes al redactar la explicación.

**Qué hicimos y por qué:**
En `agent.py` estructuramos el armado de la respuesta para separar siempre prendas propias del usuario y productos del catálogo (con código, talle, stock real y precio), incluyendo la cita `[GUIA-XX]` y un chequeo de salida que valida con expresiones regulares que todos los códigos, precios y guías nombrados pertenezcan a los datos verificados en ese turno. En el diagnóstico de restricciones priorizamos evaluar primero el color pedido por el usuario para distinguir con precisión cuándo el freno es stock agotado (Caso 4) y cuándo es presupuesto insuficiente (Caso 5).

## 8. Modelo de Machine Learning, explicabilidad y fairness por talle

**Qué pasaba:**
El objetivo general del trabajo práctico pide integrar agentes, tools, RAG y modelos de ML, y el Tema 2 propone como extensión ordenar candidatos con un puntaje de compatibilidad, compararlo con la búsqueda semántica y analizar explicabilidad o fairness. En la primera iteración no había ningún componente de ML.

**Qué hicimos y por qué:**
Creamos `modelo_ml.py` y `analisis_extension.py` apoyándonos en las notebooks de interpretabilidad y `fairlearn` de la cursada:
- Entrenamos un clasificador `LogisticRegression` estandarizado sobre 600 pares consulta-producto simulados (`Accuracy = 0.917`, `F1 = 0.902`, `ROC-AUC = 0.953` en test). Al principio vimos que un intercepto demasiado alto hacía que casi todo lo que coincidía en ocasión y presupuesto diera positivo sin importar el color o la estación; ajustamos la generación para que las seis variables (`coincide_ocasion`, `ajuste_presupuesto`, `coincide_temporada`, `formalidad_acorde`, `combina_color_propia` y `similitud_semantica`) aporten peso real y positivo.
- Comparamos el ordenamiento por similitud semántica sola contra el ranking combinado de stock + probabilidad ML en 15 escenarios: `NDCG@3` subió de `0.661` a `1.000` y la tasa de primer candidato viable pasó de `80%` a `100%`.
- Con `MetricFrame` de `fairlearn` medimos la cobertura de opciones viables entre talles estándar (`S-M-L`) y talles grandes (`XL-XXL`), encontrando una brecha de `0.75` (`100%` contra `25%` de consultas con stock viable, además de un precio mínimo promedio más caro en talles grandes).

## 9. Reemplazo del validador automático que daba falsos positivos

**Qué pasaba:**
En `evaluacion.py` se marcaba un caso como `APROBADO` si aparecía al menos una palabra de una lista (`len(coincidencias) > 0`). Por eso los casos 2 y 3 habían dado `APROBADO` aunque estaban mal resueltos, simplemente porque el texto contenía las palabras `"talle"` o `"disponible"`.

**Qué hicimos y por qué:**
Rehicimos `evaluacion.py` con 7 casos (los 5 originales más 2 conversaciones de múltiples turnos) y tres niveles de evaluación:
1. Métricas de recuperación del RAG (`Recall@3 = 1.00` y `MRR@3 = 0.9375`).
2. Validación estructural sobre el estado y el texto final (acción ejecutada, ausencia total de códigos de producto cuando faltan datos o evidencia, stock mayor a cero, suma dentro del presupuesto, mención de prenda propia y citas válidas), logrando `7/7` casos aprobados reales.
3. Un evaluador *LLM-as-a-judge* local corriendo sobre el mismo modelo de Ollama con salida JSON y rúbrica explícita, que comparamos manualmente caso por caso. En esa revisión manual vimos que el juez liviano (`qwen2.5:1.5b`) acertó en 6 de los 7 casos (`85.7%`), pero reprobó injustamente el Caso 2 porque interpretó que pedir talle y presupuesto era no responder, y en el Caso 5 copió literal el texto `"motivo breve"` del ejemplo de formato JSON. Dejamos ese hallazgo documentado porque muestra en la práctica por qué hay que calibrar y auditar a un juez LLM chico.

---

# Tercera iteración: conexión real de tools, validación de salida y separación asistente/juez

## 10. Invocación completa de `@tool` y reutilización de `ToolMessage` en `agent.py`

**Qué pasaba:**
Al analizar el comportamiento del grafo con `ToolNode`, detectamos dos problemas: por un lado, el modelo liviano (`qwen2.5:1.5b`) solo invocaba `buscar_estilo` y frenaba antes de llamar a `buscar_fichas_productos` y `consultar_inventario`; por otro, `nodo_evaluar_decision` descartaba el contenido de los `ToolMessage` devueltos por `ToolNode` y volvía a ejecutar las consultas a ChromaDB y SQLite por separado.

**Qué hicimos y por qué:**
- En `nodo_agente_tools` calculamos y pasamos explícitamente `tools_pendientes` en el estado enviado al LLM, indicándole que no responda texto libre mientras queden herramientas pendientes. Con este ajuste, incluso `qwen2.5:1.5b` pasó a invocar las tres tools (`buscar_estilo`, `buscar_fichas_productos` y `consultar_inventario`) en los casos completos (1, 4, 5 y 6).
- En `nodo_evaluar_decision` guardamos las salidas de cada `ToolMessage` en `salidas_tools` y parseamos directamente los JSON devueltos por `buscar_fichas_productos` y `consultar_inventario` (verificando coincidencia de `tipo` y `talle`), dejando las llamadas directas únicamente como respaldo determinista cuando el modelo omite alguna tool.

## 11. Limpieza de citas, claves internas y talle obligatorio en `agent.py`

**Qué pasaba:**
Al auditar las salidas observadas en `resultados_evaluacion.json` aparecieron tres detalles finos:
1. `_normalizar_citas_guia` generaba doble corchete (`[[GUIA-04]]`) cuando el LLM ya incluía corchetes en la cita.
2. Al enviar `"advertencia_prenda_propia": null` y `"candidato_descartado_por_stock": null` en el JSON de hechos, el modelo copiaba literalmente esos nombres internos en la respuesta al usuario.
3. En el Caso 7, la recomendación mencionaba el SKU `S-005` y el precio `$130`, pero omitía explicitar el talle (`L`) en el texto final.

**Qué hicimos y por qué:**
- Ajustamos el regex de `_normalizar_citas_guia` (`\[?\b(?:gu[ií]a|GUIA)[\s\-]*0?([1-8])\b\]?`) para evitar corchetes duplicados.
- Omitimos del diccionario `hechos` las claves opcionales cuando son `None`, reescribimos el prompt en lenguaje natural y bloqueamos nombres internos (`advertencia_prenda`, `candidato_descartado`, `id_producto`) dentro de `_validar_salida_rigurosa`.
- Sumamos la validación `talle_ok` en `nodo_generar_respuesta` para exigir que el talle disponible aparezca explícito en toda recomendación (activando el respaldo determinista si el LLM lo omite).

## 12. Separación del modelo asistente y el modelo juez en `.env` y `evaluacion.py`

**Qué pasaba:**
En una notebook con 8 GB de RAM, correr `qwen2.5:1.5b` hace que el asistente responda rápido y sin trabar el equipo, pero usarlo también como *LLM-as-a-judge* producía muchos falsos negativos (`acuerdo_juez_vs_estructural = 0.25`, reprobando 6 de 8 casos correctos con motivos repetitivos). Al probar con `qwen2.5:3b`, el acuerdo del juez subió a `1.0` (`8/8`), demostrando que el cuello de botella estaba en el tamaño del juez.

**Qué hicimos y por qué:**
Separamos la configuración en dos variables de entorno en `.env` y `.env.example`:
- `OLLAMA_MODEL=qwen2.5:1.5b` para el asistente conversacional (`agent.py` y `app.py`), priorizando velocidad y bajo consumo de memoria en equipos de 8 GB de RAM.
- `OLLAMA_JUDGE_MODEL=qwen2.5:3b` para el evaluador en `evaluacion.py` (con fallback a `OLLAMA_MODEL` si no se define), registrando ambos modelos en el resumen de `resultados_evaluacion.json`. Además de mejorar la calibración del juez, evita evaluar un modelo con exactamente el mismo modelo.

## 13. Ampliación del benchmark, extensión y sincronización del `README.md`

**Qué pasaba:**
El código ya incorporaba el Caso 8 multi-turno (destrabe de stock + negación de color) en `evaluacion.py` y 20 escenarios con `Kendall Tau` en `analisis_extension.py`, pero el `README.md` todavía reflejaba el diagrama viejo sin `ToolNode`, 7 casos de benchmark y 15 consultas de extensión.

**Qué hicimos y por qué:**
Sincronizamos `README.md` con la arquitectura real del grafo en `agent.py`, la tabla completa de 8 casos, las métricas actualizadas de la extensión (20 consultas: `NDCG@3` de `0.6846` en semántica pura vs. `0.9748` en ML + stock, `Kendall Tau = 0.3524`) y la auditoría manual de los veredictos del juez.

---

# Cuarta iteración: endurecimiento de validaciones, cobertura de tests y sincronización final

## 14. Correcciones de bugs en `agent.py`, `tools.py` y `app.py`

**Qué pasaba:**
Al auditar en detalle el código y las salidas de la tercera iteración detectamos seis detalles técnicos a corregir:
1. En `nodo_evaluar_decision`, al reutilizar el JSON devuelto por `consultar_inventario`, se validaba `tipo` y `talle` pero no se recalculaban `viable` ni `estado` contra el `presupuesto` real de `preferencias` (si el LLM omitía `presupuesto_maximo`, podían pasar filas por encima del tope).
2. En `tools.py`, `buscar_fichas_productos` recuperaba `k=6`, dejando siempre afuera uno de los 7 sacos del catálogo (que caía al puntaje por defecto `0.30`).
3. En `resultados_evaluacion.json`, las salidas generadas por `qwen2.5:1.5b` hablaban en tercera persona (*"El usuario tiene..."*) y filtraban menciones a *"del JSON"* (Caso 7), y `nodo_generar_respuesta` no exigía de forma explícita la presencia del precio del producto principal ni del complemento.
4. `_diagnosticar_restriccion` no contemplaba los casos en que ya se agotaron todas las alternativas viables (`excluidos`) o se descartaron todos los colores disponibles (`colores_evitar`), cayendo en un mensaje incorrecto de falta de stock.
5. En `nodo_extraer`, los patrones solo capturaban una prenda propia con color de una palabra, no cubrían variantes como *"en L"*, *"uso M"*, *"no más de 180"* o decimales como `200.0`, y no aprovechaban el resto de los campos validados de `PedidoExtraido`.
6. En `app.py`, el formateo de `precio_promedio_minimo` en la tabla de *fairness* no estaba protegido ante un eventual valor `None`.

**Qué hicimos y por qué:**
- Recalculamos `viable` y `estado` contra `presupuesto` de `prefs` al reutilizar `ToolMessage` de `consultar_inventario` y ordenamos el complemento por puntaje ML.
- Elevamos `k=10` en `buscar_fichas_productos` para cubrir todas las prendas de cada categoría.
- Endurecimos `_validar_salida_rigurosa` (bloqueando `"json"` y `"el usuario"`), reescribimos los prompts en segunda persona sin mencionar `"JSON"`, y sumamos chequeos obligatorios de precio principal y complemento en `nodo_generar_respuesta`.
- Agregamos los diagnósticos `sin_mas_alternativas` y `color_descartado` en `_diagnosticar_restriccion` y `_texto_respaldo_bloqueo`.
- Ampliamos `_normalizar_texto_basico` y `nodo_extraer` (múltiples prendas propias con colores compuestos, variantes de talle/presupuesto, limpieza de `excluidos` al cambiar la búsqueda y uso verificado de `PedidoExtraido`).
- Ampliamos `tests/test_sistema.py` de 8 a **14 tests unitarios** cubriendo todos estos escenarios (`14 passed` con `pytest`).

## 15. Explicación real de guías, respuestas cortas en turno 2, trazabilidad y robustez en Streamlit

**Qué pasaba:**
- `_texto_respaldo_recomendacion` recortaba `guias[0]["texto"].split(".")[0]`, que al comenzar el documento con `"{titulo}. {texto}"` devolvía solo el título de la guía en lugar de explicar por qué la combinación responde al evento.
- Al responder de forma breve en un segundo turno tras `"Dato faltante"` (por ejemplo *"Casamiento de noche, saco, M, 200"* o *"tengo 200"*), el normalizador perdía talle y presupuesto.
- No quedaba registrado en el estado si la redacción final había salido del LLM o del respaldo determinista, ni si Ollama estaba caído en Streamlit; y `evaluacion.py`/`analisis_extension.py` guardaban sus JSON relativos al directorio actual en lugar del directorio del repositorio.

**Qué hicimos y por qué:**
- Agregamos `_extracto_explicacion_guia` para quitar el título inicial y extraer la regla explicativa completa de la guía, y pasamos los hechos al LLM en lenguaje natural (sin JSON crudo), flexibilizando las verificaciones de formato sin resignar seguridad contra alucinaciones.
- Sumamos el modo `esperando_datos` en `_normalizar_texto_basico` para interpretar respuestas cortas en el turno 2 y agregamos `origen_respuesta` (`llm` / `respaldo_determinista` / `regla_flujo`) y `llm_disponible` al estado del grafo, al JSON de evaluación y al panel de Streamlit.
- Agregamos validaciones amigables en `app.py` (aviso si falta correr `init_db.py` o si Ollama no responde) y rutas basadas en `BASE_DIR = Path(__file__).resolve().parent` en `evaluacion.py` y `analisis_extension.py`.

## 16. Sincronización final de `.env.example`, resultados JSON y `README.md`

**Qué pasaba:**
`.env.example` todavía no incluía `OLLAMA_JUDGE_MODEL`, `README.md` conservaba dos enlaces rotos con URLs de búsqueda de Google y su tabla del benchmark correspondía a una corrida previa con `qwen2.5:3b` único en lugar del esquema `qwen2.5:1.5b` + juez `qwen2.5:3b`.

**Qué hicimos y por qué:**
- Actualizamos `.env.example` con `OLLAMA_MODEL=qwen2.5:1.5b` y `OLLAMA_JUDGE_MODEL=qwen2.5:3b`.
- Ampliamos `evaluacion.py` de 8 a **14 casos** incorporando 6 escenarios de conversación larga (4 a 5 turnos cada uno: dato faltante hasta complemento, agotamiento de alternativas con colores negados, negociación progresiva en vestidos, choque de prenda propia + fairness XXL, reordenamiento ML por cambio de estación/evento, e interrupción fuera de dominio con recuperación del hilo), con trazas `traza_turnos` y validaciones automáticas turno por turno (`test_flujos_conversacion_larga_casos_9_a_14` y `test_otra_alternativa_con_color_unico_informa_sin_mas_en_color`, llevando la suite a **16/16 tests** en verde).
- Agregamos el diagnóstico `sin_mas_en_color` para cuando el usuario pide otra alternativa teniendo fijado un color con un único SKU en catálogo (como `S-004` en verde oscuro), eliminamos el monto duplicado (`$220 o $220`) en `_texto_respaldo_bloqueo` y condicionamos la mención de advertencias en el prompt para evitar cierres como *"No hay notas de inventario"*.
- Re-ejecutamos `analisis_extension.py` y `evaluacion.py`, obteniendo **14/14 aprobados** tanto en validación estructural como en el juez `qwen2.5:3b` (`acuerdo = 1.0`, con respuestas redactadas directamente por `1.5b` en Caso 4, Caso 8 T1, Caso 9 T4 y Caso 10 T2).
- Corregimos los enlaces de `README.md`, sumamos los 6 guiones de demo multi-turno y sincronizamos la tabla de los 14 casos y la auditoría manual del juez (Caso 11) con `resultados_evaluacion.json` y `resultados_extension.json`.
