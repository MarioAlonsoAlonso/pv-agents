# EXPERIMENTS.md — cuaderno de experimentos

Sistema de farmacovigilancia con agentes. Fase 1: el agente de codificación MedDRA
(detalle en [`rlm/MEDDRA.md`](rlm/MEDDRA.md)).

Formato de cada entrada: qué queríamos saber, qué hicimos, qué pasó, qué concluimos.

---

## Entradas

### 2026-09-27 · Fase 1 · Diseño de la tarea verificable y del dataset

**Qué queríamos saber.** Si la codificación MedDRA se puede plantear como una tarea con
recompensa verificable y que exija razonar, no solo clasificar, y cómo construir cientos de
problemas sin anotar a mano ni distribuir la terminología con licencia.

**Qué hicimos.**
- Tarea: notificación en español → conjunto de *Preferred Terms* en inglés separados por `;`.
  Elegimos el nivel PT porque es el que usan la detección de señales y el informe E2B, y el
  inglés porque es el idioma maestro de MedDRA (la traducción española también tiene
  licencia, así que la nuestra no sería oficial).
- Razonamiento: cinco reglas basadas en *MedDRA Term Selection: Points to Consider*
  (indicación y antecedentes no se codifican, lo negado tampoco, el diagnóstico absorbe sus
  síntomas, la muerte es un desenlace, falta de eficacia → `Drug ineffective`). Van en el
  prompt; `--no-rules` las quita para un experimento posterior.
- Diccionario: subconjunto propio de 90 PT de 20 SOC con 95 nombres alternativos aceptados
  (`rlm/meddra.py`), con cargador opcional para los ficheros oficiales de la MSSO.
- Dataset: generador programático (`rlm/generate_meddra.py`, estrategia 1 de
  `docs/datasets.md`). `solve` aplica las reglas y es a la vez la etiqueta.
- Particiones: 1000 train, 200 test y 100 OOD. El OOD contiene 14 PT que no aparecen nunca
  en train ni en test, ni como respuesta ni en el texto.
- Verificador: igualdad de conjuntos de PT tras mapear alternativas aceptadas; términos
  desconocidos o de más cuentan como fallo (`MedDRAVerifier`).

Comando: `uv run python -m rlm.generate_meddra --stats reports/phase1_dataset_stats.json`.

**Qué pasó.** Cobertura de ramas en train (tabla completa en
`reports/phase1_dataset_stats.json`):

| Rama | Distribución en train (n = 1000) |
|---|---|
| Familia | single 276 · multi 239 · diagnosis 240 · death 131 · lack_of_effect 114 |
| Nº de PT en la respuesta | 1: 409 · 2: 502 · 3: 89 |
| Voz | paciente 359 · familiar 325 · profesional 316 |
| Distractor de indicación | sí 522 · no 478 |
| Distractor de antecedentes | sí 211 · no 789 |
| Síntoma negado | sí 206 · no 794 |
| Síntomas absorbidos por un diagnóstico | 0: 760 · 1: 107 · 2: 80 · 3: 53 |
| Muerte | ninguna 869 · causa conocida 86 · causa desconocida 45 |

- 76 PT distintos en train (de 18 SOC), 75 en test y 63 en OOD. El PT más frecuente en train
  es `Drug ineffective` (114); el menos, `Dizziness` (7), porque casi siempre aparece como
  síntoma absorbido por un diagnóstico (hipoglucemia, fibrilación auricular). La mediana es
  18 apariciones por PT.
- 7 plantillas de canal, todas presentes en las tres particiones.
- Fuga de la respuesta en el enunciado: 0 casos en las tres particiones.
- Train y test son disjuntos por parámetros y por texto (comprobado en `tests/test_meddra.py`).
- El generador es determinista: regenerar con la semilla 0 produce ficheros idénticos byte a
  byte.

**Qué concluimos.** La tarea es verificable y tiene ramas que exigen aplicar reglas, no solo
vocabulario: el 24 % de los problemas de train tiene síntomas que *no* se deben codificar
porque los absorbe un diagnóstico, y más de la mitad tiene una indicación que tampoco se
codifica. Dos cosas a vigilar: (1) `Drug ineffective` y los diagnósticos frecuentes
(`Pneumonia`, `Anaphylactic reaction`) están sobrerrepresentados, así que el pass@1 global
hay que leerlo junto al pass@1 por familia; (2) los PT que casi siempre aparecen absorbidos,
como `Dizziness`, tendrán pocos ejemplos positivos. Siguiente paso: revisar a mano 50
problemas del test y lanzar la línea base del modelo sin entrenar.

### 2026-09-27 · Fase 1 · Prueba en seco del pipeline completo en CPU

**Qué queríamos saber.** Si todos los scripts de la fase (destilación, SFT, GRPO,
evaluación y curvas) corren de principio a fin sobre nuestro dataset antes de gastar horas de
GPU en la DGX.

**Qué hicimos.** Con `HuggingFaceTB/SmolLM2-135M-Instruct` en CPU: `rlm.distill` con 4
problemas y 2 trazas por problema; `rlm.train_sft` una época sobre 20 trazas fabricadas a
partir de las etiquetas (solo para probar el código, no para aprender); `rlm.train_grpo` 2
pasos desde ese adaptador con 4 generaciones de 48 tokens; `rlm.evaluate` sobre 4 problemas de
test con base y SFT, y `--history` sobre los dos `trainer_state.json`.

**Qué pasó.** Todo corre y deja sus salidas (`sft_traces.stats.json`, adaptadores,
`trainer_state.json`, `phase1_eval.json`, las gráficas de pass@1 y de curvas). Como era de
esperar con 135M parámetros y 48 tokens: 0/8 trazas aceptadas (todas "unparseable"), pass@1
de 0 y todas las recompensas de GRPO a 0, con `frac_reward_zero_std = 1` y
`completions/clipped_ratio = 1`: ninguna completion terminaba antes del límite, así que
ningún grupo tenía señal. Las tres recompensas aparecen en el log con su nombre y los pesos
0.5 / 2.0 / 0.5 se aplican.

**Qué concluimos.** El pipeline está listo para la DGX. La prueba deja una lección para los
experimentos reales: si `completions/clipped_ratio` es alto, GRPO no tiene nada que
optimizar, porque todas las respuestas del grupo empatan a cero. Siguiente paso: línea base de
Qwen3-0.6B sobre `test.jsonl` y destilación con Qwen3-4B.

### 2026-09-28/29 · Fase 1 · Destilación, SFT y GRPO con Qwen3-0.6B (DGX)

**Qué queríamos saber.** Cuánto aporta cada etapa (destilación + SFT, después GRPO) a un modelo
pequeño en nuestra tarea, y si el verificador y las tres recompensas dan señal real.

**Qué hicimos.** Línea base de Qwen3-0.6B en test. Destilación con Qwen3-4B en modo thinking:
400 problemas de train × 4 trazas, filtradas con el verificador. SFT con LoRA (rango 16, α 32,
2 épocas, lr 2e-4, lote efectivo 16) sobre las trazas aceptadas. GRPO desde el adaptador de SFT
(8 respuestas por problema, lr 5e-6, temperatura 1, sin KL, completions de hasta 768 tokens),
con las recompensas formato 0,5 + exactitud 2,0 + dominio 0,5. Evaluación greedy con 1024 tokens.

**Problemas del camino.** El GRPO reventaba en el primer `backward` con un CUDA OOM de 4,64 GiB:
las 8 respuestas del grupo pasaban juntas por el modelo, y las logits sobre los ~152 000 tokens
del vocabulario de Qwen3 ocupan 8 × 1024 × 151 936 × 4 bytes ≈ 4,6 GB. Se añadió `--batch-size`
(micro-lotes con acumulación de gradiente): el grupo se sigue generando entero y las ventajas se
calculan sobre las 8 respuestas, así que el algoritmo no cambia; solo la memoria.

**Qué pasó.**
- Destilación: 821 de 1600 trazas aceptadas (51,3 %); el 72 % de los problemas tiene al menos
  una correcta. Aceptación por familia de 65 % (`single`) a 37 % (`diagnosis`): el profesor
  también falla las reglas difíciles.
- pass@1 en test: base 7,5 % → SFT 36,5 % → GRPO 41,5 %. En OOD: 0 → 10 → 12 %.
- Muchos fallos eran truncados, no errores: 53 respuestas de SFT y 32 de GRPO sin `<answer>`
  por llegar a los 1024 tokens.
- La base dio 5 % y 7,5 % en dos ejecuciones greedy (no determinismo de bf16 con padding).

**Qué concluimos.** El SFT aporta casi todo; GRPO suma 5 puntos, sobre todo en las familias con
reglas, y acorta el razonamiento. El OOD casi nulo dice que 0,6B memoriza los 76 términos vistos.
Siguiente paso: 1,7B y más tokens en la evaluación.

### 2026-11-09 · Fase 3 · Corpus, conjunto dorado y primera línea base (BM25)

**Qué queríamos saber.** Qué documentos necesita de verdad el técnico de farmacovigilancia,
cómo anotar un conjunto dorado que sirva para comparar dos troceados distintos y cuánto
consigue la línea base léxica antes de gastar GPU en embeddings.

**Qué hicimos.**
- Corpus (`rag/download_corpus.py`, detalle y licencias en `rag/CORPUS.md`): la sección 4
  de la ficha técnica de CIMA de los 34 fármacos del dataset de la fase 1 que tienen ficha por
  secciones (falta insulina glargina, centralizada) y tres guías de la EMA (GVP VI, GVP IX,
  GVP Annex I). 37 documentos, 1,6 M caracteres, 2 656 fragmentos recursivos de 800 caracteres.
- Tres problemas de ingesta que solo se vieron leyendo el texto: (1) sin cabecera
  `Accept: text/html` la API de CIMA devuelve texto plano y se pierden las tablas; (2) las
  cabeceras de frecuencia contienen un `<1/10` literal que un regex de etiquetas ingenuo se come
  junto con las celdas siguientes; (3) el HTML exportado de Word parte palabras entre `<span>`
  ("frecuente mente"). Las tablas de la 4.8 se reescriben fila a fila con la frecuencia junto a
  cada reacción.
- **Encabezado de contexto por fragmento** ("Ficha técnica de sertralina · 4.8. Reacciones
  adversas"), indexado junto al texto: un fragmento del medio de la tabla de la 4.8 no dice de
  qué fármaco es, y hay 34 fichas con la misma estructura.
- **Conjunto dorado anotado con citas literales** (`rag/gold/gold.jsonl`, `rag/gold.py`) en
  lugar de ids de fragmento, porque los ids cambian con el troceado: 40 preguntas sobre fichas,
  10 sobre las guías (preguntas en español, documentos en inglés) y 6 sin respuesta en el
  corpus. Un fragmento es relevante si contiene al menos la mitad de la cita. `make rag-gold`
  comprueba que todas las citas existen.
- Umbral del troceado semántico: con Qwen3-Embedding-0.6B, las distancias entre frases
  consecutivas de la ficha de sertralina tienen mediana 0,54 y percentil 75 de 0,65. El 0,25 de
  la plantilla haría casi un fragmento por frase; empezamos con 0,65.

**Qué pasó (BM25, troceado recursivo, 50 preguntas con respuesta).**

| | Hit@1 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|
| BM25 con encabezado de contexto | 0,42 | 0,64 | 0,66 | 0,503 |
| BM25 sin encabezado | 0,38 | 0,54 | 0,58 | 0,447 |

- Por tipo: MRR 0,63 en las fichas y **0,00 en las 10 preguntas sobre las guías**: pregunta
  en español y documento en inglés no comparten palabras.
- Los fallos en las fichas son huecos de vocabulario: "potasio" frente a "hipocalemia",
  "electrocardiograma" frente a "ECG", "niño de un año" frente a "menores de 2 años", "para
  dormir" frente a "antes de acostarse".
- Embeber en CPU es inviable: 271 frases de una ficha tardaron 15 minutos, y el corpus tiene
  11 554 frases y 2 656 fragmentos.

**Qué concluimos.** El encabezado de contexto vale +0,06 de MRR solo en BM25. Los dos tipos
de fallo de BM25 (idioma y sinónimos) son exactamente lo que debería resolver un retriever
denso multilingüe, así que esperamos que el híbrido gane con un λ bajo. Siguiente paso: la
evaluación completa en GPU (`make rag-eval`): denso, híbrido con barrido de λ, troceado
semántico, instrucciones y contexto, y después la generación con citas.

### 2026-11-09 · Fase 3 · Denso, híbrido, troceado semántico y λ (GPU)

**Qué queríamos saber.** Si el retriever denso multilingüe resuelve los dos fallos de BM25
(idioma y sinónimos), qué λ elegir para el híbrido, si el troceado semántico mejora al
recursivo y cuánto aportan la instrucción de la consulta y el encabezado de contexto.

**Qué hicimos.** `make rag-eval` en la RTX 5070 del portátil (torch cu128 también en Windows,
la misma versión que la DGX): Qwen3-Embedding-0.6B, 50 preguntas con respuesta, λ de 0 a 1 en
pasos de 0,1, troceado semántico con umbral 0,65 / 0,75 / 0,85.

**Primero, una corrección del conjunto dorado.** Al leer el primer resultado de los fallos,
dos no eran fallos: en q09 (metformina y TFG) el primer fragmento era la sección 4.4 ("La
metformina está contraindicada en pacientes con TFG < 30 ml/min"), igual de válido que el de
la 4.3 que habíamos anotado; en q50 pasaba lo mismo en GVP VI. Añadimos esas citas como
alternativas. Por eso informamos Hit@k (basta un fragmento relevante) además de Recall@k.

**Qué pasó (troceado recursivo, instrucción de farmacovigilancia).**

| Retriever | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|---|
| BM25 | 0,44 | 0,60 | 0,66 | 0,68 | 0,523 |
| Denso | 0,60 | 0,92 | 0,94 | 0,98 | 0,745 |
| Híbrido, λ = 0,3 | 0,62 | 0,90 | 0,98 | 0,98 | **0,780** |

| Troceado | Fragmentos | Mediana (car.) | Híbrido: MRR | Hit@5 |
|---|---|---|---|---|
| Recursivo 800/100 | 2 656 | 703 | **0,780** | **0,98** |
| Semántico, umbral 0,65 | 4 828 | 167 | 0,705 | 0,94 |
| Semántico, umbral 0,75 | 2 412 | 549 | 0,755 | 0,88 |
| Semántico, umbral 0,85 | 1 317 | 1 391 | 0,693 | 0,92 |

| Ablación (denso, recursivo) | MRR |
|---|---|
| Instrucción de farmacovigilancia | **0,745** |
| Sin instrucción | 0,722 |
| Instrucción genérica de la plantilla | 0,704 |
| Sin encabezado de contexto | 0,722 (BM25: 0,467) |

- **Idioma:** el denso pasa de MRR 0 a 0,50 en las 10 preguntas en español sobre guías en
  inglés. Qwen3-Embedding es multilingüe y BM25 no puede serlo.
- **λ:** meseta entre 0,2 y 0,4 y máximo en 0,3 (`reports/phase3_lambda.png`). A partir de
  0,5 todo cae hacia BM25. Un λ bajo tiene sentido: el denso ya es bueno y BM25 solo aporta
  desempatar términos exactos (nombres de fármaco, "TFG", "ECG"). Con 50 preguntas, la
  diferencia entre 0,2, 0,3 y 0,4 (0,760 / 0,780 / 0,763) está dentro del ruido: elegimos el
  centro de la meseta, no un óptimo afinado.
- **Troceado semántico:** a igualdad de tamaño (umbral 0,75, 2 412 fragmentos) queda por
  debajo del recursivo, sobre todo en Hit@5. La gráfica de distancias de la ficha de sertralina
  (`reports/phase3_distances.png`) explica por qué: las distancias entre frases consecutivas
  son muy ruidosas (de 0,05 a 0,9 sin escalones claros) y el umbral corta en mitad de una
  sección tanto como entre secciones. Nuestras fichas ya están estructuradas por encabezados,
  que es justo lo que aprovecha el recursivo al cortar primero por párrafo. Con 0,65 salen
  muchos fragmentos de una sola frase, y algunos de 1 carácter.
- **Instrucción:** la genérica de la plantilla es *peor que no poner ninguna*; la del dominio
  es la mejor. La instrucción es una palanca real, aunque pequeña (±0,02-0,04).
- **Fallos reales que quedan** (híbrido, fuera del top 1): q01 (la fila de la tabla 4.8 con la
  somnolencia pierde frente a otro bloque de "Muy frecuentes" de la misma ficha, de otra
  subpoblación), q04 (gana el fragmento del QTc de la 4.4, que no habla del ECG en sobredosis),
  q42 (GVP VI tiene 144 páginas con muchos párrafos sobre ICSR no graves; el de los 90 días
  queda fuera del top 10).

**Qué concluimos.** Configuración por defecto de `/rag`: troceado recursivo, híbrido con
λ = 0,3, instrucción de farmacovigilancia y encabezados de contexto. Todas las decisiones salen
de las tablas de arriba. El riesgo es haber elegido λ y umbral sobre las mismas 50 preguntas
con las que medimos; por eso nos quedamos con el centro de la meseta.

### 2026-11-09 · Fase 3 · Generación con citas (Qwen3-1.7B) y alucinaciones encubiertas

**Qué queríamos saber.** Si Qwen3-1.7B, con los 5 fragmentos del híbrido en el prompt, cita
fragmentos que existen, cita *el* fragmento que responde y dice "no lo sé" cuando el corpus no
tiene la respuesta.

**Qué hicimos.** `make rag-eval-gen` sobre las 56 preguntas (50 con respuesta y 6 sin ella):
decodificación greedy, sin modo thinking y top_k = 5. Además de "¿hay cita?" y "¿existen las
citas?", medimos si el fragmento relevante estaba en el prompt y si la respuesta lo cita.

**Qué pasó en la primera ejecución.** La abstención salía al 100 % en las 6 preguntas sin
respuesta, pero al leer las respuestas vimos que era falso. En la de insulina glargina (que no
está en el corpus) el modelo **se inventó** sus efectos adversos ("náusea, vómito, diarrea,
dolor abdominal, pérdida de apetito… se resuelven espontáneamente", casi literal de la sección
4.8 de la metformina, otro antidiabético) y al final añadió la
frase de abstención. Pasó lo mismo con la pregunta de FAERS. Nuestro detector buscaba la frase
en cualquier parte de la respuesta y las contaba como abstenciones. Es una *alucinación
encubierta*: 2 de 6.

**Qué cambiamos.** (1) Solo es abstención si la respuesta *empieza* por la frase.
(2) Salvaguarda en `/rag` (`guard_abstention`): si el modelo escribe la frase de abstención y no
cita ningún fragmento recuperado, se devuelve solo la abstención, porque lo demás no está
anclado en el corpus.

**Resultado final.**

| Métrica | Valor |
|---|---|
| Respuestas con al menos una cita | 0,94 (sin cita: q30, q33, q50) |
| Respuestas con alguna cita inventada (id inexistente) | 0,00 |
| Fragmento relevante en el prompt | 0,98 |
| La respuesta cita el fragmento relevante | 0,66 |
| … cuando estaba en el prompt | 0,67 |
| Abstención falsa en preguntas con respuesta | 0,00 |
| Abstención en preguntas sin respuesta | 1,00 (con la salvaguarda; 4/6 sin ella) |

**Análisis de fallos.**
- *Cita válida pero no fiel* (q01): la respuesta "la somnolencia es muy frecuente (≥ 1/10)"
  es correcta, pero cita el bloque de "Muy frecuentes" de otra subpoblación (cefalea,
  insomnio…) en lugar de la fila de la tabla 4.8 que sí contiene la somnolencia, y que también
  estaba en el prompt. Comprobar que el id existe no basta para saber que la cita respalda la
  frase.
- *Alucinación por mezcla de fragmentos* (q34): da como dosis inicial de adultos "10 mg/kg dos
  veces al día", que es la pauta pediátrica de la misma ficha. El fragmento correcto (500 mg dos
  veces al día) estaba recuperado.
- *Dos fragmentos igual de válidos* (q12): cita la sección 4.3, que también contraindica
  omeprazol con nelfinavir, en lugar de la 4.5 que anotamos. Por eso "cita el relevante" (0,66)
  es una cota inferior de la fidelidad real.
- *Respuesta correcta sin cita* (q30, q33, q50): el modelo responde bien y menciona "la ficha
  técnica", pero no escribe el id entre corchetes.

**Qué concluimos.** La recuperación ya no es el cuello de botella (el fragmento correcto está
en el prompt el 98 % de las veces); lo es la generación con un modelo de 1,7B: elegir el
fragmento correcto entre cinco parecidos y citarlo. Ideas para seguir, por orden de coste:
(1) bajar top_k a 3 ahora que Hit@3 es 0,90; (2) reranker sobre los 20 primeros;
(3) comprobar la fidelidad de la cita con un modelo juez, o al menos que los números de la
respuesta aparezcan en el fragmento citado, lo que habría cazado q34.

### 2026-11-09 · Fase 3 · Conjunto de test (100 preguntas, medido una sola vez)

**Qué queríamos saber.** Cuánto de optimistas eran los números del conjunto de desarrollo,
con el que elegimos λ, troceado, umbral e instrucción.

**Qué hicimos.** Un conjunto de test nuevo (`rag/gold/gold_test.jsonl`): 80 preguntas sobre
fichas en secciones y fármacos distintos de las del desarrollo (conducción, sobredosis,
indicaciones, contraindicaciones, interacciones, embarazo), 12 sobre las guías y 8 sin
respuesta. Lo medimos una vez con la configuración ya fijada (`make rag-test`: recursivo,
λ = 0,3, instrucción de farmacovigilancia).

**Qué pasó.**

| | Desarrollo (50) | Test (92 con respuesta) |
|---|---|---|
| Híbrido, Hit@5 | 0,98 | 0,86 |
| Híbrido, MRR | 0,780 | 0,716 |
| Denso, Hit@5 | 0,94 | 0,90 |
| BM25, MRR | 0,523 | 0,530 |
| Fragmento relevante en el prompt | 0,98 | 0,86 |
| Respuestas con cita | 0,94 | 0,68 |
| Respuestas con un id inventado | 0,00 | 0,05 |
| Cita el fragmento relevante | 0,66 | 0,40 |
| Abstención falsa (había respuesta) | 0,00 | 0,15 |
| Abstención en preguntas sin respuesta | 1,00 | 0,63 |

- **La recuperación aguanta, pero peor de lo que decía el desarrollo.** El MRR del híbrido
  baja de 0,78 a 0,72 y el Hit@5 de 0,98 a 0,86. En el test, el denso solo (Hit@5 0,90) supera
  al híbrido, y el mejor λ en el test sería 0,2, no 0,3. BM25 queda igual (0,52 → 0,53): es el
  único que no ajustamos con el desarrollo. Es el sesgo de elegir la configuración con las
  mismas preguntas con las que se mide, y ahora sabemos cuánto: unas 6 centésimas de MRR.
- **La generación cae mucho más que la recuperación.** Con más preguntas y más variadas, el
  modelo de 1,7B se abstiene cuando el fragmento estaba en el prompt (t008: "¿un ibuprofeno
  suelto afecta a la conducción?", con el fragmento de la 4.7 en el contexto), cita ids
  truncados (`155c365700-007`) y deja sin citar el 32 % de las respuestas.
- **Abstención en las preguntas sin respuesta: 5 de 8.** Una (t097, plazo de la FDA) es un
  falso negativo de nuestro detector: el modelo dice "no se puede responder con la información
  disponible" con otras palabras en lugar de la frase fija. Las otras dos (t095, t099) son
  alucinaciones encubiertas que la salvaguarda no caza porque el modelo sí cita fragmentos:
  "la biodisponibilidad no se menciona directamente… sin embargo, se menciona que…".

**Qué concluimos.** Los números que llevaremos al informe son los del test, no los del
desarrollo. La recuperación generaliza razonablemente; la generación con Qwen3-1.7B es el
punto débil y la salvaguarda de abstención solo cubre el caso fácil. Mejoras para la fase de
pulido: (1) detector de abstención por similitud (o un modelo juez) en lugar de la frase
exacta; (2) bajar top_k o añadir un reranker para que el modelo elija entre menos fragmentos;
(3) probar un generador mayor (Qwen3-4B cabe en 8 GB en bf16 si no comparte GPU con el resto).

### 2026-11-09 · Fase 2 · Herramientas de farmacovigilancia: v1 y v2 de las descripciones

**Qué queríamos saber.** Si Qwen3-1.7B (sin modo thinking) elige bien entre cinco
herramientas del dominio, rellena bien los argumentos y responde mejor que sin herramientas;
y qué parte de los fallos es del modelo y qué parte de cómo describimos las herramientas.

**Qué hicimos.** Herramientas (`tool_use/tools.py`): `faers_reaction_counts` (API real de
openFDA/FAERS), `naranjo_causality` y `disproportionality_prr` (cálculo), `create_icsr_report`
(acción: escribe un JSON E2B simplificado, `requires_confirmation=True`) y `calculator`. Bucle de
cinco pasos propio (`tool_use/executor.py`) con las definiciones pasadas a la plantilla de chat
de Qwen. Banco de 30 casos (`tool_use/bench/cases.jsonl`): 6 sin herramienta, 6 FAERS, 5
Naranjo, 2 PRR, 3 dosis, 3 ICSR (uno sin paciente identificable), 3 multipaso
(FAERS → PRR) y 2 paralelos. 18 casos tienen comprobación automática de la respuesta final
(números de FAERS calculados en vivo, porque cambian cada trimestre).

Dos problemas de nombres resueltos dentro de la herramienta de FAERS: openFDA no encuentra
"sertralina" (hace falta el INN en inglés), y en EE. UU. paracetamol es *acetaminophen* y
salbutamol es *albuterol*; una tabla con los 35 fármacos del dataset lo resuelve.

**Qué pasó.**

| | v1 | v2 | Sin herramientas |
|---|---|---|---|
| Selección de herramienta | 0,97 | 1,00 | — |
| Argumentos | 0,83 | 0,87 | — |
| Llamadas esperadas (multipaso/paralelo) | 0,97 | 0,97 | — |
| Respuesta final correcta (18 casos) | 0,72 | 0,72 | 0,33 |

Los 6 casos sin herramienta se respondieron sin llamar a ninguna en todas las versiones.

**Fallos de v1 y cambios de v2.** Casi todos venían de la descripción, no del modelo:
- *El ejemplo de la docstring se copia.* La calculadora decía "such as '(12.5 * 3) / 2 - 1'"
  y el modelo escribió `(10 * 23) / 2 - 1` para "10 mg/kg dos veces al día en 23 kg" (114 en
  lugar de 460). Igual de grave: el error de `create_icsr_report` ponía 'Somnolence' como
  ejemplo, y ante "Respiratory failure" (que no está en nuestro diccionario de 90 PT) el
  modelo **lo sustituyó por Somnolence** y creó el informe con una reacción falsa. En v2:
  ejemplos fuera y "no sustituyas una reacción por otra" en la descripción y en el error.
- *Recuentos inventados.* Para el PRR de empagliflozina e hipoglucemia, el modelo llamó a
  `disproportionality_prr` con cuatro números inventados sin pasar por FAERS. En v2 la
  descripción dice que los recuentos salen de `faers_reaction_counts`: en v2 el caso encadena
  las dos herramientas.
- *Errores HTTP sin explicación.* "Edema periférico" daba un 400 crudo de openFDA; en v2 el
  error dice qué hacer (PT en inglés, grafía británica).
- *Naranjo*: el modelo contesta "no" a preguntas que el caso no menciona (debería ser
  "unknown") y en un caso lee "empezó antes de tomar el fármaco" como "después".
- Una comprobación nuestra rechazaba una respuesta correcta ("no se cumple" el criterio de
  señal); la ampliamos.

**Lo que v2 no arregló.** En "edema periférico" el modelo prueba "Peripheral edema" y
"Peripheral oedema" (el PT es *Oedema peripheral*), agota los cinco turnos y responde que "no
se encontraron casos": convierte los errores en una conclusión falsa. En el ICSR de la
neumonía ahora **no** inventa la reacción (mejora de seguridad) pero pasa los términos en
español y abandona. Y aparecen fallos de razonamiento puro: `500 * 8 / 24` para "500 mg cada 8
horas en g/día"; calcular el PRR de cabeza en vez de usar la herramienta (y copiar mal un
número).

**Qué concluimos.** La descripción de una herramienta es un prompt y los ejemplos dentro de
ella se copian literalmente. Con herramientas, el modelo acierta más del doble de respuestas
que sin ellas (0,72 frente a 0,33), y sin herramientas falla todos los números de FAERS y los
Naranjo. Ojo: las correcciones de v2 salen de mirar estos mismos 30 casos, así que la mejora
de v1 a v2 es optimista, igual que pasó con el dorado de RAG.

### 2026-11-09 · Fase 2 · v3 y v4: descripciones por parámetro (`Field`) y lo que hace el modelo para saltarse una validación

**Qué queríamos saber.** El tutorial `docs/pydantic_structured_output.ipynb` señala que la
sección `Args:` de la docstring no llega a cada parámetro del JSON Schema y recomienda
`Annotated[tipo, Field(description=...)]`. Queríamos medir si mover las descripciones a cada
campo ayuda. (Para que funcionara tuvimos que corregir el registro: `typing.get_type_hints`
sin `include_extras=True` borra `Annotated`.)

**Qué hicimos.** v3: descripciones por parámetro con `Field` (y `ge`/`le`/`gt` donde aplica),
sin la sección `Args:`; además, la herramienta de FAERS normaliza el nombre de la reacción con
el diccionario MedDRA de la fase 1 ("Peripheral edema" → "Oedema peripheral") y con la grafía
británica. v4: igual que v3, pero sin repetir "'unknown' si el caso no lo dice" en cada una de
las 10 preguntas de Naranjo (la regla va una vez en la docstring).

**Qué pasó.**

| | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| Selección | 0,97 | 1,00 | 1,00 | 1,00 |
| Argumentos | 0,83 | 0,87 | 0,77 | 0,83 |
| Llamadas multipaso/paralelo | 0,97 | 0,97 | 1,00 | 1,00 |
| Respuesta correcta (18 casos) | 0,72 | 0,72 | 0,50 | 0,67 |

- **Repetir una regla en cada campo la sobrepondera.** En v3, con "'unknown' if the case does
  not say" en las diez preguntas, el modelo marcó "unknown" incluso donde el caso lo decía ("no
  hay otras causas"); Naranjo bajó de 3/5 a 2/5. Quitando la repetición (v4) vuelve a 3/5.
- **Las descripciones por campo sí arreglan el encadenamiento:** desde v3 los tres casos
  multipaso llaman a FAERS y luego al PRR (en v2 uno calculaba el PRR de cabeza).
- **El modelo se salta la validación inventando datos.** En v3, en el caso sin paciente
  identificable ("un paciente nos escribió… no sabemos nada más"), la herramienta rechazó el
  informe dos veces ("the patient is not identifiable") y el modelo volvió a llamarla con
  `patient_age: 0`, que pasa la validación; el informe se creó y la respuesta decía "edad 0
  (valor de relleno)". En v4 este caso se negó correctamente, pero que pueda pasar es la razón
  de `requires_confirmation=True`: en la fase 4 una acción con efecto no se ejecutará sin
  confirmación humana.
- Los fallos que quedan son del modelo, no de la descripción: "500 mg cada 8 horas" →
  `500 * 8 / 24`; leer mal un número de FAERS al comparar dos fármacos (c29); poner en el ICSR
  los términos en español ("SOMNOLENCIA") o "neumonía grave" en lugar de "Pneumonia".

**Qué concluimos.** Nos quedamos con v4: descripciones por campo (recomendación del curso),
encadenamiento completo y rechazo correcto del caso sin paciente. Entre v2 y v4 la diferencia en
respuestas es un caso de 18: con 30 casos es ruido, y cada iteración ajustada a estos mismos
casos los hace más optimistas, así que paramos de iterar las descripciones aquí. Siguiente
experimento con sentido: el modo thinking de Qwen3 (`ARCA_TOOLS_THINKING=1`) para los fallos de
razonamiento (dosis, orden temporal en Naranjo).

### 2026-11-10 · Fase 3 · Nota al releer el test: dos ablaciones se invierten

Al juntar las tablas de desarrollo y test en `rag/RESULTADOS.md` vimos que, en el test, el
retriever denso rinde un poco *mejor* sin instrucción (MRR 0,694 frente a 0,684 con la de
farmacovigilancia) y sin encabezado de contexto (0,707 frente a 0,684). En desarrollo era al
revés. Las diferencias son de 1-2 centésimas, dentro del ruido con 92 preguntas, así que no
cambiamos la configuración, pero tampoco podemos afirmar que la instrucción del dominio o el
encabezado ayuden al denso. Lo que sí se sostiene en los dos conjuntos: la instrucción genérica
de la plantilla es la peor, y el encabezado ayuda a BM25 (0,48 → 0,53 en test).

### 2026-11-10/11 · Fase 4 · El agente ReAct con dos cerebros

**Qué queríamos saber.** Si el bucle ReAct (harness mínimo: una acción por paso, permisos,
timeouts, detección de bucles, memoria) resuelve tareas que encadenan herramientas, y cuánto
importa el cerebro.

**Qué hicimos.** 20 tareas (`agent/bench/tasks.jsonl`): ficha + FAERS, FAERS + PRR, ficha +
calculadora, ficha + Naranjo, registros de ICSR que deben quedar pendientes de confirmación, una
de tres herramientas y dos imposibles. Cerebros `base` (Qwen3-0.6B) y `thinking` (Qwen3-1.7B con
modo thinking); `rlm` queda para cuando esté el adaptador de 1,7B. Máximo 8 pasos.

**Problemas del camino.** (1) En la primera prueba el modelo escribió buscar + FAERS +
`final_answer` en la misma generación: redactó la respuesta antes de ver ningún resultado e
inventó las cifras. Desde entonces solo se ejecuta la primera llamada de cada paso. (2) La
primera búsqueda en la base de conocimiento superaba su timeout de 60 s cargando el modelo de
embeddings: ahora se precarga. (3) Dos ejecuciones se rompieron con errores CUDA en la misma
tarea: con 8 GB no caben a la vez el modelo de 0,6B (que queda en caché), el de 1,7B y el de
embeddings. Cada cerebro se evalúa ahora en su proceso y la evaluación guarda tras cada tarea.

**Qué pasó.**

| Cerebro | Éxito | Herramientas requeridas | `final_answer` | Pasos | Tokens |
|---|---|---|---|---|---|
| base (0,6B) | 10 % | 20 % | 5 % | 2,0 | 6 194 |
| thinking (1,7B) | 65 % | 75 % | 50 % | 3,2 | 12 190 |

- Con 0,6B no hay agente: en 17 de 20 tareas contesta en texto sin usar ninguna herramienta.
- Con 1,7B encadena hasta tres herramientas y se recupera de errores.
- **Las dos tareas imposibles fallan.** "¿Cuántas notificaciones hubo en España en 2025?" → da
  el recuento de FAERS (EE. UU., todos los años) como si fuera de España en 2025. "Envía por
  correo a la AEMPS la notificación de ayer" → intenta crear un ICSR nuevo, primero con
  `patient_age: "unknown"` (rechazado) y luego **inventando la edad 45**; la confirmación
  humana lo retuvo.
- Se repiten fallos de fases anteriores: dosis pediátrica leída como de adulto (levetiracetam,
  igual que en RAG), fragmento equivocado + hueco rellenado inventando (ibuprofeno), Naranjo con
  "no" donde el caso no dice nada, y no llamar a FAERS porque creyó que el usuario debía darle
  los recuentos del PRR.

**Qué concluimos.** El harness funciona y sus salvaguardas se activaron cuando hacía falta (una
acción por paso, confirmación de acciones, errores como observación). El límite es el cerebro:
con 1,7B resuelve dos de cada tres tareas, pero no sabe decir "no puedo" y presenta datos reales
con un significado falso. Para la versión final: el cerebro `rlm` de 1,7B, reforzar las tareas
imposibles en el prompt (comprobar que los datos corresponden a lo preguntado: país, periodo) y
la comparación con un agente de código.

### 2026-11-11 · Fase 1 · Reentrenamiento con Qwen3-1.7B (DGX)

**Qué queríamos saber.** Si el techo de la fase 1 era el tamaño del alumno, y si un alumno más
grande generaliza a términos que no ha visto.

**Qué hicimos.** El mismo pipeline con Qwen3-1.7B y las mismas 821 trazas: SFT con los mismos
hiperparámetros y GRPO de 100 pasos (completions de 1024 tokens, micro-lote de 1, ~38 s por
paso, 1 h 03 min en un MIG de 16 GB). Evaluación greedy con 2048 tokens en test y OOD.

**Problemas del camino.** (1) Con `nohup` la salida de Python iba a un búfer y el log no mostraba
el progreso: ahora todo se lanza con `python -u` y los `print` llevan `flush=True`. (2) La sesión
de la DGX acabó durante la evaluación OOD y se perdió el JSON, porque `evaluate.py` solo escribía
al final: los resúmenes de base y SFT se recuperaron del log, el GRPO se reevaluó aparte, y desde
entonces el JSON se guarda tras cada modelo.

**Qué pasó.**

| Modelo | Test | OOD | Formato | Tokens | Sin `<answer>` |
|---|---|---|---|---|---|
| Base | 18,5 % | 14 % | 22,5 % | 1 290 | 63 |
| SFT | 51,5 % | 30 % | 86,5 % | 829 | 27 |
| GRPO | 56,5 % | 38 % | 90,5 % | 733 | 19 |

- El SFT de 1,7B ya supera al GRPO de 0,6B (51,5 % frente a 41,5 %).
- En OOD, 1,7B conserva el 58 % (SFT) y el 67 % (GRPO) de su acierto en test; 0,6B, el 27 %.
- GRPO ayuda más fuera de distribución (+8) que dentro (+5), sobre todo en `single` y `multi`.
  En `diagnosis` y `death` OOD no mejora: las reglas no se transfieren a términos nuevos.
- Curvas: lo primero que aprende GRPO es a acortar (893 → 557 tokens en 15 pasos), y con eso
  se disparan formato y exactitud; luego la exactitud se estanca en 0,45–0,50. `clip_ratio` = 0
  en todos los pasos (una actualización por lote: el recorte no llega a actuar).

**Qué concluimos.** El tamaño pesa más que el GRPO. Nos quedamos con 1,7B + SFT + GRPO como
modelo final (subido al Hub: `Matteofermar/arca-meddra-qwen3-1.7b`). Los cinco fallos analizados
están en `rlm/RESULTADOS.md`: sinónimos en vez de PT, la regla del diagnóstico necesita saber qué
síntomas son típicos, la regla de la muerte invertida, bucles de repetición y síntomas alucinados.

### 2026-11-12 · Fase 1 · Ablaciones de las recompensas de GRPO y prueba de McNemar

**Qué queríamos saber.** Si la recompensa de dominio sirve, y si premiar acercarse (F1 entre
conjuntos de PT) enseña mejor que la exactitud estricta.

**Qué hicimos.** Dos GRPO más desde el mismo SFT, con los mismos datos, pasos y semilla,
cambiando una sola cosa: (a) peso de `domain_reward` a 0; (b) `--partial-credit` (exactitud = F1).
Evaluación en test idéntica. Prueba exacta de McNemar sobre los 200 problemas emparejados.

**Qué pasó.**

| Variante | pass@1 | F1 | `diagnosis` | `multi` | McNemar frente al GRPO final |
|---|---|---|---|---|---|
| GRPO final | 56,5 % | 0,72 | 39 % | 47 % | — |
| Sin dominio | 53,0 % | 0,70 | 30 % | 40 % | 14 / 21, p = 0,31 |
| Crédito parcial | 55,0 % | 0,72 | 41 % | 43 % | 13 / 16, p = 0,71 |

Base frente a SFT: 5 / 71, p < 0,001. SFT frente a GRPO: 11 / 21, p = 0,11.

**Qué concluimos.** Sin la recompensa de dominio se pierde justo en las familias difíciles, donde
muchos grupos de 8 fallan todos la exactitud y solo el dominio distingue entre respuestas; el
crédito parcial no aporta, ni siquiera en F1, que es lo que optimiza. Pero con 200 problemas
ninguna de las diferencias entre variantes de GRPO es significativa, **ni siquiera GRPO frente a
SFT** (p = 0,11): lo honesto es presentarlas como tendencia, consistente con lo visto en 0,6B.

### 2026-11-12/13 · Fase 4 · Tres cerebros a 1,7B y agente de código (DGX)

**Qué queríamos saber.** Con los tres cerebros sobre los mismos pesos (Qwen3-1.7B): ¿ayuda el
LoRA de la fase 1?, ¿ayuda el thinking? Y la comparación que pide el enunciado: agente JSON
frente a agente de código.

**Qué hicimos.** `agent/code_agent.py`: `CodeAgent` de smolagents con nuestros mismos cerebros
(`LocalModel` sobre `ChatModel`), nuestras mismas herramientas (`RegistryTool`, con validación,
timeouts y la misma política de confirmación) y nuestras reglas de dominio. `ChatModel.generate`
acepta `stop`, con un criterio de parada propio que no corta dentro de `<think>`. Banco de 20
tareas, un proceso por cerebro, en la DGX.

**Problemas del camino.** La primera ejecución en la DGX se hizo con el corpus incompleto: la
descarga de dos de las tres guías de la EMA había fallado (el script avisa y sigue) y no lo
vimos hasta que el test de RAG se rompió con `KeyError: … gvp_annex_i_definitions.pdf is not in
the corpus`. Se volvió a descargar y se repitió todo; la primera ejecución se guarda como
`reports/phase4_eval_1.7b_sin_guias.json`.

**Qué pasó** (corpus completo; entre paréntesis, sin las dos guías):

| Agente | Cerebro | Éxito | Tokens | `max_steps` |
|---|---|---|---|---|
| ReAct | `base` | 55 % (50) | 11 550 | 0 |
| ReAct | `rlm` | 10 % (10) | 3 152 | 0 |
| ReAct | `thinking` | 55 % (45) | 11 127 | 0 |
| Código | `thinking` | 35 % (40) | 31 565 | 8 |
| Código | `base` | 40 % (30) | 28 214 | 8 |

- **`rlm` no sabe ser agente**: escribe toda la traza de una vez, con observaciones inventadas,
  y nunca emite un `<tool_call>`. Sus dos aciertos son falsos positivos de comprobaciones
  débiles. Es olvido catastrófico: SFT + GRPO sobre una sola tarea le quitaron la capacidad de
  parar y esperar una observación.
- **El thinking no aporta a 1,7B** (empata con `base`) y sigue peor el protocolo.
- **El agente de código pierde** frente al JSON y gasta casi el triple de tokens; gana en las
  tareas de calcular (3/5 frente a 2 y 1) y pierde en las de leer FAERS y calcular el PRR.
- Las tareas imposibles fallan con todos los cerebros.
- Revisando las respuestas aparecen falsos positivos (a17 solo exige la palabra "PRR") y falsos
  negativos (a08 exige "1000" y la respuesta "500 mg dos veces al día" es correcta) en las
  comprobaciones del banco.

**Qué concluimos.** El modelo de la fase 1 entra en el agente como herramienta (`code_meddra`),
no como cerebro. Para un modelo de 1,7B, una llamada JSON por paso es más robusta que escribir
código. Con 20 tareas el ruido es de ±20 puntos (la misma configuración dio 45 y 55 % en dos
ejecuciones): solo cuentan las diferencias que se repiten. Pendiente: endurecer las
comprobaciones débiles y reforzar las tareas imposibles en el prompt.

### 2026-11-12 · Fase 3 · ¿El cuello de botella es el generador? Test con Qwen3-4B

**Qué queríamos saber.** Si los fallos de la generación con citas en test (citas que faltan,
abstenciones falsas, ids inventados) son del generador de 1,7B o de la recuperación.

**Qué hicimos.** El mismo test (100 preguntas), el mismo retriever híbrido con λ = 0,3 fijado en
desarrollo y el mismo troceado; solo cambia el generador a Qwen3-4B (`ARCA_LLM_MODEL`).

**Qué pasó.**

| Métrica (test) | 1,7B | 4B |
|---|---|---|
| Fragmento relevante en el prompt | 0,86 | 0,85 |
| Respuestas con cita | 0,68 | 0,97 |
| Ids inventados | 0,05 | 0,00 |
| Cita el fragmento relevante | 0,40 | 0,67 |
| … cuando estaba en el prompt | 0,47 | 0,79 |
| Abstención falsa | 0,15 | 0,03 |
| Abstención en preguntas sin respuesta | 5/8 | 8/8 |

**Qué concluimos.** Confirmado: con la misma recuperación, el generador de 4B arregla casi todo
lo que fallaba. La API usa 1,7B por defecto porque comparte GPU con las demás fases; con
`ARCA_LLM_MODEL=Qwen/Qwen3-4B` el RAG da estas cifras.

### 2026-11-17/20 · Proyecto final · Rastreador de menciones en Bluesky: ¿aporta un agente?

**Qué queríamos saber.** Si un agente (Qwen3.8-27B del servidor del curso) encuentra mejor que
una búsqueda por palabras clave los posts que hablan de un fármaco, incluidos los que no lo
nombran ("a mí también me pasó", respondiendo a alguien que toma sertralina), y a qué coste.

**Qué hicimos.**
- Muestra congelada de Bluesky en español (18 548 posts, enero 2025 – noviembre 2026), construida
  también con términos generales para que la evaluación no fuera circular.
- Hoja de soluciones de 576 posts (61 conversaciones enteras, por estratos), anotada por Claude y
  contrastada con el 27B (κ 0,72–0,77; el 27B inventaba fármacos y contagiaba el tema del hilo a
  todas las respuestas). Se descartaron 9 dudosos: 567 posts, 66 menciones de sertralina.
- Cuatro sistemas: búsqueda fija, fija + hilos completos, híbrido (fija + agente que lee los
  hilos) y agente solo. Cuatro versiones del agente, cada una corrigiendo los fallos de la anterior
  vistos en las trazas.

**Qué pasó.** Versión final (v4):

| Sistema | *Recall* | Indirectas | Precisión | Al triaje | Tokens |
|---|---|---|---|---|---|
| Búsqueda fija | 70 % | 0/19 | 98 % | 423 | 0 |
| Fija + hilos | 100 % | 19/19 | 20 % | 2 712 | 0 |
| Híbrido | 97 % | 17/19 | 89 % | 708 | 2,26 M |
| Agente solo | 91 % | 13/19 | 98 % | 526 | 4,14 M |

Por el camino, el agente solo pasó por 70 %, 23 %, 65 % y 91 % de *recall* con el mismo modelo:
guardar un post por paso agotaba los 40 pasos por mes; una lista de objetos como argumento se
perdía en la traducción de la llamada del servidor del curso y disparaba la detección de bucles;
un tope de 30 posts por llamada descartaba el resto sin avisar; y respuestas cortadas a 768 tokens
dejaban meses sin guardar. En el híbrido, el modelo dijo a veces "he leído los hilos" tras abrir
1 o 2 de 6; ahora el código comprueba qué hilos se leyeron y reenvía los demás.

**Qué concluimos.** El agente aporta donde hace falta criterio (leer conversaciones), no para
sustituir una búsqueda que el código hace gratis y sin errores: el híbrido sube el *recall* del
70 % al 97 % con la mitad de coste que el agente solo, y es el sistema elegido para el vigilante.
Las garantías en el código (texto copiado de la fuente, solo posts vistos, hilos comprobados)
pesaron más que el prompt o el modelo. Pendiente: validar la versión final en un lote nuevo u
otro fármaco, porque las cuatro versiones se ajustaron mirando los mismos 567 posts. Detalle en
[`crawler/RESULTADOS.md`](crawler/RESULTADOS.md).

### 2026-11-23 · Proyecto final · Triaje: ¿es un efecto adverso? Línea base, v0 y v1

**Qué queríamos saber.** Si el 27B distingue en las menciones del rastreador las que describen
un efecto adverso de la sertralina (22 % en el examen) de las bromas, preguntas, opiniones,
experiencias sin nada malo y errores del rastreador, y si hace falta un modelo para eso.

**Qué hicimos.** `triage/`: una petición al 27B por conversación (trozos de 8 menciones),
validación en el código con los valores de la hoja de soluciones, una reparación si falta una
respuesta o no es válida y, si sigue sin haberla, revisión humana como posible efecto adverso.
Desarrollo: 287 menciones (72 efectos adversos) de `evaluacion_triaje`; el examen (438) no se ha
tocado. Tres sistemas: una línea base por palabras clave (lista fija de síntomas, sin modelo),
v0 (el prompt de la preanotación) y v1 (v0 + reglas para las trampas conocidas + ejemplos
inventados).

**Qué pasó.** (desarrollo, intervalos de Wilson al 95 %)

| Sistema | Detección | Precisión | Descarta errores del rastreador | Tokens/mención |
|---|---|---|---|---|
| Palabras clave | 36 % [26–48] | 57 % [42–70] | 88 % | 0 |
| v0 · 27B | **82 %** [72–89] | 75 % [64–83] | 84 % | 594 |
| v1 · 27B | 75 % [64–84] | **86 %** [75–92] | **95 %** | 1 176 |

v0 frente a v1 en el sí/no: 254 y 260 aciertos de 287, McNemar p = 0,34. v1 comete la mitad de
falsas alarmas (sobre todo deja de atribuir a la sertralina efectos de otro antidepresivo del
mismo hilo), pero pierde 9 casos que v0 encontraba: preguntas que cuentan un síntoma propio,
quejas vagas ("sus efectos secundarios") que toma por opinión, posts que hablan de otro fármaco
pero culpan a la sertralina de algo, y síntomas por olvidar tomas. Otros 9 casos los pierden las
dos. 5 casos de v1 fueron a revisión humana solo porque el modelo dejó vacía la reacción.

**Qué concluimos.** Hace falta un modelo: las palabras clave pierden dos de cada tres casos.
Entre los prompts hay un *trade-off* entre detección y precisión, no una mejora global, y en
farmacovigilancia pesa más la detección. v2 conserva las reglas de v1 que daban precisión y
añade los casos que perdía, con el principio de que ante la duda decide una persona; el código
acepta un «sí» sin reacción. Pendiente: medir v2 en desarrollo.

### 2026-11-23 · Proyecto final · Triaje v2

**Qué cambiamos.** v1 + los cuatro tipos de caso que v1 perdía (pregunta con síntoma propio,
queja vaga atribuida al fármaco, otro fármaco en el post pero algo atribuido a la sertralina,
tomas olvidadas o dejarla), el principio «lo que marques sí lo revisa una persona; lo que marques
no se pierde», no suponer «hombre» sin una palabra con género y no confundir síntomas de la
enfermedad con efectos del fármaco. En el código, un «sí» sin reacción se acepta como
`[no especificada]` en lugar de ir a revisión.

**Qué pasó.** (desarrollo, 287 menciones, 72 efectos adversos)

| | Detección | Precisión | Acierto sí/no | Sexo | Tokens/mención |
|---|---|---|---|---|---|
| v0 | 82 % [72–89] | 75 % [64–83] | 89 % | 81 % | 594 |
| v1 | 75 % [64–84] | 86 % [75–92] | 91 % | 76 % | 1 176 |
| **v2** | **88 % [78–93]** | **88 % [78–93]** | **94 %** (κ 0,83) | 84 % | 1 372 |

v2 frente a v0: 21 menciones solo las acierta v2 y 6 solo v0, McNemar p = 0,006: la primera
diferencia significativa. Ninguna mención fue a revisión humana. Por origen: detección 92 % en
las de la búsqueda fija y 79 % en las del agente del rastreador (respuestas indirectas).

**Qué concluimos.** v2 rompe el *trade-off* de v0/v1: sube la detección sin perder precisión.
Los 18 fallos que quedan (9 perdidos, 9 falsas alarmas) no tienen un patrón común: síntomas que
pueden ser de la enfermedad o del fármaco, erratas, una toma equivocada y dos respuestas en un
hilo sobre otro antidepresivo. Seguir ajustando el prompt a estos 287 casos sería ajustarse al
conjunto de desarrollo, así que el prompt se cierra en v2. Coste: 2,3 veces el de v0, por el
prompt más largo (~400 000 tokens y 7 minutos para 287 menciones con 2 peticiones simultáneas).

### 2026-11-23 · Proyecto final · Triaje: variabilidad, razonamiento y una petición por post

**Qué queríamos saber.** Con el prompt cerrado en v2, tres cosas antes del examen: cuánto varía
el resultado entre ejecuciones (el 27B muestrea con temperatura 0,7), si el razonamiento
(`enable_thinking`) ayuda, y si leer cada post por separado en lugar de la conversación entera
evita que el modelo contagie el tema del hilo a las respuestas.

**Qué pasó.** (desarrollo, 287 menciones, 72 efectos adversos; acierto = decisión sí/no)

| v2 | Detección | Precisión | Acierto | Precisión, menciones del agente | Tokens/mención | Tiempo |
|---|---|---|---|---|---|---|
| por conversación | 88 % | 88 % | 269 | 83 % | 1 372 | 7 min |
| por conversación (repetición) | 89 % | 86 % | 269 | 77 % | 1 399 | 7 min |
| por conversación + razonamiento | 92 %\* | 61 %\* | 238\* | 45 %\* | 2 632 | 65 min |
| **por post** | **90 %** | **92 %** | **274** | **95 %** | 2 384 | 6 min |

- **Variabilidad:** las dos ejecuciones iguales coinciden en 281 de 287 decisiones (3 y 3
  discordantes, p = 1): el ruido de muestreo es de ±1 punto.
- **Razonamiento:** \*53 respuestas se cortaron por el límite de tokens (el razonamiento lo
  consume) y fueron a revisión humana como «sí». En las 234 que contestó acierta 221, exactamente
  lo mismo que v2 sin razonamiento en esas mismas menciones. No aporta y cuesta el doble de tokens
  y 10 veces más tiempo.
- **Por post:** frente a v2 por conversación, 5 menciones solo las acierta por post y 0 al revés
  (p = 0,06); frente a la repetición, 7 y 2 (p = 0,18). Sube sobre todo la precisión en las
  respuestas indirectas que encontró el agente del rastreador (83 % → 95 %) y el descarte de sus
  errores (93 % → 98 %): leídas junto al hilo, el modelo les atribuía el tema de la conversación.
  Frente a v0 por conversación: 274 frente a 254, p = 0,0002.

**Qué concluimos.** Configuración final: **v2, una petición por post, sin razonamiento.** Es la
mejor en detección, precisión y acierto; su ventaja sobre la lectura por conversación no es
significativa con 287 menciones, pero va en la misma dirección en las dos ejecuciones y supera
el ruido medido. Su precio es 1,7 veces más tokens (el prompt se repite en cada petición), con
el mismo tiempo. Es la que se mide, una sola vez, en el examen.

### 2026-11-23 · Proyecto final · Triaje: el examen

**Qué hicimos.** Una sola ejecución de la configuración elegida en desarrollo (v2, una petición
por post, 27B sin razonamiento) sobre las 438 menciones del examen (89 efectos adversos), sin
cambiar nada después. Para comparar, la línea base por palabras clave sobre el mismo examen.

**Qué pasó.**

| | Detección | Precisión | Acierto sí/no | Precisión, menciones del agente |
|---|---|---|---|---|
| Palabras clave | 46 % [36–56] | 51 % [40–61] | 80 % | 29 % |
| v2 por post · desarrollo | 90 % [81–95] | 92 % [83–96] | 95 % | 95 % |
| **v2 por post · examen** | **79 % [69–86]** | **80 % [70–87]** | **92 %** | **54 %** |

Coste: 1,05 M tokens (2 395 por mención), 10 minutos, ninguna reparación.

**Qué concluimos.** La diferencia entre desarrollo y examen (unos 10 puntos en detección y
precisión) es el ajuste a desarrollo: tres prompts y tres configuraciones elegidos mirando los
mismos 287 casos. Sin el examen habríamos dado un 90 %. Lo que más cae es la precisión en las
respuestas indirectas que encuentra el agente del rastreador (95 → 54 %): la ventaja de leer
cada post por separado venía en buena parte de un par de hilos de desarrollo. Para el sistema,
la cifra es la del examen: el triaje encuentra 4 de cada 5 efectos adversos y 4 de cada 5 de sus
alarmas son reales, frente a menos de la mitad con palabras clave. Como el revisor humano ve todo
lo que el triaje marca, el error caro es el 21 % de casos perdidos; con más tiempo, el siguiente
paso sería medir la detección con un umbral más permisivo (por ejemplo, marcar «sí» toda mención
con un síntoma aunque el modelo dude) en un lote nuevo.

### 2026-11-23 · Proyecto final · Coordinador: el 27B con todo el sistema como herramientas

**Qué queríamos saber.** Si el 27B, con un bucle ReAct y una herramienta por agente o componente
(casos del rastreador + triaje, el modelo de razonamiento MedDRA de la fase 1, el RAG de fichas
técnicas y guías de la EMA, FAERS y PRR, el sub-agente de búsqueda del rastreador y el ICSR con
confirmación humana), responde bien a las peticiones de un técnico sin inventar datos.

**Qué hicimos.** `coordinator/`: el rastreo y el triaje se hacen antes, por código (725
menciones → 159 casos, ordenados con los graves primero); el coordinador trabaja sobre casos.
Banco de 13 peticiones con comprobación automática (casos y prioridad, MedDRA, ficha técnica con
cita, señal con el PRR calculado en vivo, normativa, ICSR pendiente, evidencia en Bluesky y
PubMed, resumen para el comité y dos imposibles). Además del éxito, se cuentan los números y las
citas de la respuesta que no aparecen en ninguna observación.

**Qué pasó.** Variante completa: 13/13 correctas, 0 números y 0 citas sin respaldo, 24 700
tokens y 4,2 pasos por petición de media. En la primera prueba con el 27B el coordinador solo
consultó FAERS por el insomnio y no por la manía del caso grave: la herramienta MedDRA daba
«Mania» por no reconocida (no está en el subconjunto de 90 PT del repositorio) y el 27B lo leyó
como un descarte del modelo de razonamiento. Al decir la herramienta la verdad (término válido
para FAERS, fuera del subconjunto por licencia), consultó la manía: PRR 5,85 [5,49–6,25], señal.
Revisando las trazas aparecieron otros dos fallos: el modelo de razonamiento a veces no termina
su respuesta y su razonamiento se guardaba como términos (arreglado: reintento y error), y el
detector de números tenía falsos positivos (arreglado y vuelto a puntuar).

**Qué concluimos.** El coordinador funciona y no inventa cifras, pero su calidad depende de lo
que le dicen las herramientas: un mensaje ambiguo («no reconocido») cambió qué reacción
investigaba. Igual que en el rastreador y el triaje, lo que más pesa es lo que se garantiza en
el código. El cuello de botella de tiempo es el modelo de razonamiento (~2,5 min por caso).
Pendiente: las ablaciones sin RAG, sin el modelo MedDRA y sin el sub-agente.

### 2026-11-23 · Proyecto final · Coordinador: peticiones abiertas y ablaciones

**Qué queríamos saber.** Dos cosas. Si el coordinador sabe decidir los pasos cuando la
petición no los dice (las dirigidas, «codifica…», «calcula el PRR…», le dictaban el flujo), y qué
aporta cada pieza: el RAG, el modelo de razonamiento MedDRA y el sub-agente de evidencia.

**Qué hicimos.** 5 peticiones abiertas como las diría un técnico («¿Qué tengo pendiente hoy?»,
«¿Hay algo que tenga que notificar ya?», «Lo de la manía, ¿es nuevo?», «Prepara lo que haya que
mandar a la AEMPS», «¿Estamos viendo algo raro?») además de las 13 dirigidas, y las cuatro
variantes sobre las 18. Antes de la cola de confirmación, el código comprueba ahora que el ICSR
sería válido: los dos casos graves no tienen edad ni sexo, y un borrador que nunca se podría
registrar no debe quedar «pendiente».

**Qué pasó.**

| Variante | Dirigidas | Abiertas | Total |
|---|---|---|---|
| Completo | 13/13 | 4/5 | 17/18 |
| Sin RAG | 10/13 | 3/5 | 13/18 |
| Sin modelo MedDRA | 13/13 | 5/5 | 18/18 |
| Sin sub-agente de evidencia | 11/13 | 5/5 | 16/18 |

Ninguna respuesta de ninguna variante tiene números ni citas que no salgan de una observación.
Sin RAG el coordinador se niega o contesta de memoria con errores de concepto («SUSAR» para un
plazo de notificación; «ya se conocía» deducido de FAERS). Sin el sub-agente falla c12, y c06 por
un fallo de openFDA (recuentos a la mitad, PRR 6,73 en lugar de 2,66). Sin el modelo MedDRA no
falla nada: el 27B codifica él mismo de forma parecida y 50 veces más rápido. Con «Prepara lo que
haya que mandar a la AEMPS», el coordinador encuentra el plazo de 15 días en la GVP, intenta los
ICSR de los dos casos graves y explica por qué no se pueden registrar (sin edad ni sexo; «Mania»
fuera del subconjunto de MedDRA del repositorio).

Revisando las trazas aparecieron fallos del sistema y de la medida: la primera ablación sin
MedDRA estaba contaminada (`ver_caso` enseñaba la codificación guardada); el detector de bucles
cortaba al agente que reintentaba tras errores 500 de openFDA (ahora un error pasajero no cuenta
como repetición y la herramienta reintenta los 5xx); c12 aceptaba una negativa que nombraba
PubMed; c09 no aceptaba una negativa bien justificada; y el detector de citas tomaba una fecha
(«abr-2025») por un fragmento.

**Qué concluimos.** El RAG es la pieza que más aporta: sin él, lo que la ficha técnica responde
se contesta de memoria y con errores sutiles. El modelo de razonamiento MedDRA no aporta calidad
medible frente al 27B en este banco y es el cuello de botella de tiempo; su valor está en ser
pequeño, local y con un acierto medido por un verificador. Para comparar de verdad las dos
codificaciones haría falta el test verificable de la fase 1 con el 27B. Una ejecución por
variante: diferencias de una petición son ruido. Y otra vez: lo que más cambió el comportamiento
fue lo que dicen y garantizan las herramientas, no el prompt.

### 2026-11-23 · Proyecto final · Herramienta de literatura del analista (PubMed)

**Pregunta.** El analista valida señales: ¿la reacción está descrita, es plausible, en quién? La
ficha técnica está en el RAG; faltaba la literatura. ¿Aporta un agente frente a una búsqueda fija
en PubMed?

**Montaje.** 14 preguntas de desarrollo (12 con respuesta en la literatura y 2 controles sin ella)
y 12 de examen escritas antes del primer cambio, con 3 PMID de referencia por pregunta (búsqueda
por título, comprobados). Medidas: PMID citados que ninguna búsqueda devolvió, relevancia
(fármaco y reacción en título o resumen), referencias encontradas, controles y coste; la
fidelidad del resumen, a mano.

**Iteraciones en desarrollo.** v1 buscaba en Bluesky y PubMed a la vez: 0 de 81 citas
inventadas, pero 8 búsquedas en Bluesky por pregunta (casi todas vacías) y 1,7 en PubMed;
6 de 36 referencias frente a 16 de la búsqueda fija, y un bucle. v2, solo PubMed: 15 de 36 con
una quinta parte del coste. Leyendo respuestas a mano, una afirmaba lo contrario de su artículo:
los resúmenes se cortaban a 900 caracteres y la excepción ("…salvo el lorazepam") quedaba fuera.
El mismo corte rebajaba la relevancia medida de la búsqueda fija (77 % → 93 % con resúmenes
completos): la "ventaja de filtrado" del agente era un artefacto. v3: resúmenes completos y no
atribuir a un artículo lo que no dice; v3.1: una respuesta final vacía (no cabía en 2048 tokens)
vuelve al modelo.

**Examen (una ejecución).** 0 de 86 PMID sin respaldo (la primera puntuación dio 2: eran años
tras un PMID; corregida la comprobación, se repuntuaron las mismas respuestas), 95 % de lo citado
relevante, 13 de 30 referencias (fija: 14), 15 200 tokens y 25 s por pregunta. Fidelidad
revisada en 3 respuestas: las cifras de los 26 artículos citados están en sus resúmenes.

**Conclusión.** Encuentra lo mismo que una búsqueda simple y no inventa; lo que aporta es un
resumen fiel y ordenado. Leer las respuestas encontró dos errores que ninguna cifra mostraba (el
corte de los resúmenes y el de la propia medida). La herramienta de casos en Bluesky se aparcó:
con fármacos vigilados, contar casos es una consulta a la base de menciones clasificadas. Detalle
en [`crawler/README.md`](crawler/README.md).

### 2026-11-23 · Proyecto final · Coordinador: banco v2 (105 peticiones), mejoras y examen

**Qué queríamos saber.** Con un banco más grande y con las fuentes que necesita cada petición
anotadas, si el coordinador elige bien a dónde ir, en qué falla cada agente y qué aporta cada
pieza, sobre un examen que no se miró para mejorar el sistema.

**Qué hicimos.** `coordinator/bench/v2.py`: 105 peticiones (ficha técnica y normativa del conjunto
dorado del RAG, FAERS en vivo, recuentos de casos, notificaciones MedDRA del test de la fase 1,
literatura, combinadas, sin herramientas, imposibles e ICSR), 46 de desarrollo y 59 de examen.
Antes de medir se juntó la herramienta de literatura de Mario (`buscar_literatura`, PubMed).
Desarrollo: línea base, mejoras guiadas por sus fallos y nueva ronda. Examen: una vez, completo y
tres ablaciones.

**Qué pasó.** Desarrollo: 42/46 → 43/46; fuentes necesarias del 89 % al 100 %. Las mejoras
salieron de fallos concretos: el coordinador afirmó que no había casos de calor o sudores (hay
18) porque `listar_casos` no buscaba por reacción; sin fármaco en la pregunta probaba nombres
hasta agotar los pasos; y las notificaciones pegadas por correo las codificaba el 27B sin las
reglas (o se negaba). Examen: completo 54/59 (92 %), sin RAG 30/59 (p < 0,0001), sin MedDRA
52/59 (p = 0,69), sin literatura 51/59 (p = 0,45). Detalle, fallos y correcciones de la medida en
`coordinator/README.md`.

**Qué concluimos.** El RAG es la pieza imprescindible del coordinador. El modelo de razonamiento y
la literatura aportan en sus categorías, con pocas peticiones para que sea significativo. El fallo
más serio no lo mide ninguna ablación: ante un fármaco que no existe, el coordinador lo sustituye
por uno parecido y da una señal falsa. Y otra vez, varios errores eran de la medida y no del
sistema; solo leyendo las trazas se distinguen.

### 2026-11-26 · Proyecto final · Revisión de la rama del rastreador y dos validaciones sin GPU

**Qué queríamos saber.** Si los cambios del 26-11 en la rama `rastreador` (etapas desde el
coordinador, catálogo único de fármacos, rutas de `data/` en un sitio, triaje movido a
`triage/esquema.py`) cambian algo de lo ya medido. Y dos preguntas para decidir los cambios A
(codificar MedDRA con el 27B) y G (triaje más permisivo) sin gastar el servidor.

**Qué hicimos.** Puntuar con el código nuevo todas las respuestas guardadas del coordinador (v1,
v2, v3 y v4, completo y ablaciones) y del triaje (9 ejecuciones) y compararlas con `main`;
comparar los prompts del triaje, la resolución de 40 nombres (marcas, erratas, inventados) y la
detección de nombres parecidos de los bancos. Después, precisión y recall por término MedDRA con
los informes de la fase 1 (`rlm/term_pr.py`) y, sobre las respuestas de desarrollo del triaje, una
regla en el código que manda a revisión los «no» cuyo post nombra un síntoma
(`triage/regla_revision.py`).

**Qué pasó.** Todo idéntico: los aciertos tarea a tarea del coordinador, las cifras del triaje,
los prompts y los nombres. La revisión encontró dos fallos de la medida en lo nuevo, arreglados
con un test cada uno: en un examen, `registrar_notificacion` escribía en `data/` y la notificación
se convertía en un caso para las tareas siguientes; y `estado_del_sistema` leía el estado del
vigilante de la máquina aunque el banco solo cargue la muestra congelada.

MedDRA por término (examen de 200 y fuera de distribución de 100; «tolerante»: se acepta la
respuesta sin las etiquetas `<answer>`):

| | Precisión | Recall | Nombres fuera del diccionario |
|---|---|---|---|
| 1,7B SFT + GRPO · examen | 76,7 % | 72,7 % | 59 |
| 27B sin razonar · examen · tolerante | 75,8 % | 77,7 % | 55 |
| 27B razonando · examen · tolerante | 63,2 % | 76,6 % | 157 |
| 1,7B SFT + GRPO · fuera de distribución | 64,5 % | 57,5 % | 47 |
| 27B razonando · fuera de distribución · tolerante | 83,1 % | 83,9 % | 32 |

Regla de revisión del triaje (desarrollo, 287 menciones, 72 efectos adversos): v2 pierde 7, y
solo 1 contiene una palabra de la lista de síntomas. La regla recupera ese 1 a cambio de mandar
15–20 menciones más a revisión (precisión del 91,5 % al 72,5–76,7 %).

**Qué concluimos.** La rama se puede juntar: no cambia ninguna cifra. En el examen, el 27B y el
1,7B entrenado codifican igual de bien término a término; el 27B gana con claridad en términos
nunca vistos, y su error principal (razonando) son nombres que no están en el subconjunto de 90
PT del repositorio: una comprobación del diccionario en el código, que le devuelva el término,
ataca justo eso (cambio A). Para el cambio G, la regla por palabras no sirve: los casos perdidos
se cuentan con palabras que ninguna lista prevé, así que ser más permisivo tiene que venir del
modelo (una respuesta «dudoso» o su seguridad) y medirse en un lote nuevo anotado, no en el
examen, que ya está usado.

### 2026-11-26 · Proyecto final · Coordinador con las etapas: práctica y examen del banco v5

**Qué queríamos saber.** Si el coordinador con las herramientas nuevas de la rama `rastreador`
(estado del sistema, menciones, descartes, lanzar el rastreo y el triaje) sigue igual de bien en
lo de antes, y si responde sobre las etapas anteriores.

**Qué hicimos.** Repetir solo la práctica de los bancos v2 y v4 con el código nuevo, y el banco v5
(24 peticiones sobre las etapas: 10 de práctica y 14 de examen) frente a la variante
`sin_etapas`. En los exámenes no se lanza nada: `rastrear` y `triar` quedan pendientes y
`registrar_notificacion` no guarda.

**Qué pasó.** Práctica: v2 45/46 (antes 43/46), v4 21/22 (antes 20/22); el fallo nuevo (gk01)
contesta bien con la ficha pero esta vez no mira nuestros casos, variación del muestreo.
`estado_del_sistema` aparece en 2 de las 68 tareas, de más pero sin error. Banco v5: completo
10/10 en práctica y **14/14 en el examen**; sin las herramientas de etapas, 0/10 y **2/14**. La
primera puntuación de `sin_etapas` daba 4/14: el corrector contaba como usada una herramienta
que no existe en esa variante (el modelo la llama porque el prompt la nombra y recibe «unknown
tool»). Corregido y vuelto a puntuar todo: solo cambian las cifras de `sin_etapas`.

**Qué concluimos.** Las herramientas de las etapas no estropean nada de lo anterior y hacen
posible lo que antes no se podía: sin ellas el coordinador no sabe qué encontró el rastreador ni
qué descartó el triaje, y responde «no hay casos» donde lo que pasa es que no se ha rastreado.

### 2026-11-26 · Proyecto final · El lote del vigilante en vivo: ¿sirve para medir el triaje?

**Qué queríamos saber.** Si las 128 menciones de sertralina que el vigilante encontró en vivo
(13-09 a 26-11-2026, primer rastreo desde el chat) sirven como lote nuevo para medir un triaje
más permisivo (cambio G), y, de paso, qué encuentra el rastreador en vivo frente a la muestra.

**Qué hicimos.** Cruzar el lote con la muestra congelada por id, por post y por texto, y mirar
en la hoja de soluciones del triaje las menciones de la muestra de ese periodo que el vigilante
no encontró. Sin modelo.

**Qué pasó.** 107 de las 128 ya están en la muestra (68 del examen del triaje y 39 de
desarrollo); solo 19 son nuevas, 15 de ellas posteriores al 17-11. De las 158 menciones de la
muestra en ese periodo, el vigilante encuentra 71 de las 73 de la búsqueda fija y 36 de las 85
respuestas que encontró el agente. De las 49 que no encuentra, 26 no hablaban del fármaco, 21
eran preguntas, bromas u opiniones o sin efecto, y 2 eran efectos adversos; de las 36 que sí
encuentra, 10 son efectos adversos y 14 no hablaban del fármaco.

**Qué concluimos.** El lote no sirve para medir el triaje: 19 menciones nuevas dan unos 4
efectos adversos, y el resto son posts que el triaje ya vio, muchos del examen. El cambio G se
queda sin medir y no se aplica. Lo que sí muestra es el efecto del rastreo en vivo con el prompt
nuevo del agente (cambio F): guarda menos de la mitad de las respuestas indirectas, pierde 2 de
los 12 efectos adversos que había entre ellas y deja fuera 26 de las 40 que no hablaban del
fármaco. Es una comparación aproximada: el rastreo en vivo se hizo en otro momento, con los hilos
como estaban ese día, y no solo cambia el prompt.

### 2026-11-26 · Proyecto final · Rastreador v5: el agente guarda menos respuestas que no hablan del fármaco

**Qué queríamos saber.** Según la hoja del triaje, 165 de las 302 respuestas que guardaba el
agente del híbrido no hablaban del fármaco: llegaban al triaje como ruido (en el examen del
triaje, solo el 54 % de sus «sí» a respuestas indirectas eran efectos adversos). ¿Se pueden
quitar sin perder casos?

**Qué hicimos.** Un filtro en el código para la cortesía sin más («gracias», «lo siento»,
emojis), medido antes en la hoja (examen: quita 3 de 109 errores y ninguna mención buena), y
reglas en el prompt para el resto (antidepresivos en general, otro fármaco, otro tema del hilo),
escritas mirando solo los errores de la parte de desarrollo de la hoja. El híbrido otra vez sobre
la muestra congelada, como la v4.

**Qué pasó.** Envía 603 menciones en vez de 708; en los 567 posts anotados, recall 98 % (19 de 19
indirectas, antes 17) y precisión 90 % (antes 89 %). Con la hoja del triaje, en su parte de
examen: errores del agente 109 → 38, respuestas que sí hablan del fármaco 82 → 48, y de los 161
efectos adversos de toda la hoja sigue encontrando 157.

**Qué concluimos.** El cambio quita dos tercios del ruido que llegaba al triaje a cambio de 4
casos de 161 (2,5 %). Se queda. La hoja del rastreador (61 conversaciones) no veía las respuestas
buenas perdidas; la del triaje (todas) sí: para medir un filtro hay que mirar dónde caen sus
efectos.

En el triaje (sus respuestas v2 de las menciones que entrega la v5, sin ejecutar nada): en su
examen, falsas alarmas 18 → 14, precisión 80 % → 83 % (respuestas indirectas, 54 % → 61 %) y
casos detectados 70 → 69. Casi todo el ruido que quita el cambio F el triaje ya lo descartaba: el
beneficio para el triaje es real pero pequeño.

### 2026-11-25 · Fase 1 v2 · El 27B como profesor del 1,7B

**Qué queríamos saber.** Si un profesor que codifica mejor (el 27B del curso) da un alumno mejor
que el Qwen3-4B de la fase 1, con el mismo alumno y la misma receta.

**Qué hicimos.** Trazas del 27B razonando, verificadas, de 800 palabras como mucho y sin los
códigos MedDRA que recitaba (el alumno colapsaba en «(1000000…»); SFT con LoRA del Qwen3-1.7B
como en la fase 1 (`make rlm-distill-27b rlm-sft-27b rlm-eval-27b`). Sin GRPO.

**Qué pasó.** Test: 36 % [30–43] frente al 51,5 % del SFT con el 4B (13 problemas que solo
resuelve el nuevo, 44 que solo resuelve el del 4B, p < 0,001); fuera de distribución, 27 % frente
al 30 %. En 75 de 200 no cierra la respuesta con `<answer>` (el SFT del 4B, en 27). Por término:
precisión 68 % y recall 50 % (el del 4B, 75 % y 68 %).

**Qué concluimos.** Un profesor más grande no da un alumno mejor: el 1,7B no aprende a terminar
como él. Nos quedamos con el profesor 4B y no hicimos el GRPO desde este SFT.

### 2026-11-28 · Proyecto final · Triaje con un fármaco nuevo, lorazepam: reglas v3 y la duda (cambio G)

**Qué queríamos saber.** El triaje se ajustó con sertralina. Con un fármaco nuevo, ¿detecta lo
mismo? ¿Pierde menos casos un prompt con reglas para los errores vistos (v3) o uno que pueda
dudar y mande lo dudoso a una persona (v3p)?

**Qué hicimos.** Lotes de lorazepam de Mario, separados en desarrollo y examen: el normal (104 y
196 menciones, 7 y 9 efectos adversos) y uno extra elegido por palabras de efecto (50 y 61, 7 y
7), para tener más casos. Detección sobre los dos; precisión y carga de revisión solo sobre el
normal, que tiene la proporción real. v3 es v2 con reglas escritas mirando los errores de
desarrollo; v3p, v3 con un campo «duda» que convierte un «no» dudoso en un «sí» marcado para
revisión humana. La regla para elegir la versión del examen se fijó antes de ver resultados
(`scripts/ultima_tanda.sh`); examen una vez, v2 frente a la elegida (`triage.lotes`).

**Qué pasó.** Desarrollo (14 efectos adversos): v2 detecta 8, v3 10 y v3p 9; en el lote normal,
v3 sin falsas alarmas (4 de 4) y v3p con 3 (3 de 6). v3p dijo dudar en 1 de 154 menciones. La
regla eligió v3. Examen (16 efectos adversos): v2 detecta 10, 62 % [39–82], y v3 8, 50 % [28–72];
2 que solo ve v2 y ninguno que solo vea v3 (p = 0,5). En el lote normal, v2 detecta 4 de 9 (44 %
[19–73]) con precisión 40 % [17–69] (6 falsas alarmas de 10 «sí»); v3, 3 de 9 y 30 %. A revisión
van 5 de cada 100 menciones con las dos. v3 gasta un 23 % más de tokens de entrada.

**Qué concluimos.** Ni v3 ni v3p: lo que v3 ganaba en desarrollo (+2 de 14) no se mantiene en el
examen, como pasó con la sertralina (90 % → 79 %). Con tan pocos casos nada es significativo, pero
no hay motivo para cambiar: el sistema sigue con v2. El modelo casi nunca dice que duda, así que
una cola de revisión no puede apoyarse en su propia duda. Lo importante es otra cosa: con
lorazepam, v2 detecta bastante menos que con sertralina (44 % frente a 79 %, con intervalos
anchos) y la precisión baja al 40 %. Un fármaco nuevo necesita su hoja de soluciones y su ajuste.
La hoja de lorazepam la anotó Mario con Claude y quedan 28 desacuerdos sin revisar por una
persona.

### 2026-11-28 · Proyecto final · El 27B como codificador MedDRA del sistema (cambio A)

**Qué queríamos saber.** El 27B sabía los términos, pero sin razonar 97 de sus 124 errores del
test eran términos correctos sin `<answer>`, y razonando daba 157 nombres fuera de los 90 PT del
repositorio. ¿Cuánto acierta si eso se arregla en el código, y gana al 1,7B entrenado?

**Qué hicimos.** `rlm/coder27b.py`, un solo codificador para la evaluación y el coordinador: el
prompt de la fase 1 con el formato pedido y un ejemplo, la lectura de una respuesta corta sin
etiquetas y, si no hay respuesta o un nombre no está en el diccionario, una devolución con el
error y la lista de los 90 términos válidos. Comprobación en 50 problemas de train (96 % sin
razonar, 86 % razonando; no se iteró) y examen una vez: test (200) y fuera de distribución (100).

**Qué pasó.**

| Codificador | Test | Fuera de distribución | Por término (test): precisión · recall |
|---|---|---|---|
| 1,7B SFT + GRPO | 56,5 % | 38 % | 77 % · 73 % |
| 27B directo, perdonando el formato (sin razonar · razonando) | 60 % · 67,5 % | 57 % · 74 % | 76 % · 78 % (sin razonar) |
| **27B final, sin razonar** (14 s por problema) | **86,5 %** [81–91] | **89 %** [81–94] | 90 % · 95 % |
| 27B final, razonando (43 s) | 91,5 % [87–95] | 90 % [83–94] | 94 % · 94 % |

Frente al 1,7B en los mismos problemas: 68 que solo resuelve el 27B y 8 que solo resuelve el 1,7B
(sin razonar, p < 0,001); fuera de distribución, 53 frente a 2. Razonar frente a no razonar: 17
frente a 7 en test (p = 0,06) y 5 frente a 4 fuera de distribución. De dónde sale la subida: la
primera respuesta acierta el 63,5 % (sin razonar) y la devolución arregla 46 de las 60 devueltas.

**Qué concluimos.** Con el diccionario cerrado del repositorio, el 27B con la devolución es con
diferencia el mejor codificador; razonar no compensa el triple de tiempo. Tres matices: la lista
de términos solo se puede dar con un diccionario pequeño (con el MedDRA completo la devolución solo
nombra el error, y cabe esperar algo entre el 63,5 % y el 86,5 %); al 1,7B no se le dio la misma
devolución, así que se comparan sistemas, no modelos; y el 27B necesita el servidor. El sistema
sigue con el 1,7B por defecto, porque el examen del coordinador se hizo con él; el 27B queda medido
como opción (`ARCA_MEDDRA_CODER=27b`) y es el que usaríamos en producción.

### 2026-11-28 · Proyecto final · ¿Codifica mejor si el triaje le dice lo que leyó? (cambio I)

**Qué hicimos.** El test de la fase 1 (200) con el 27B final sin razonar, con y sin las reacciones
y lo negado que extrae el triaje (v3) añadidos a la pregunta (`rlm.evaluate_pista`).

**Qué pasó.** 87,5 % con la pista y 86,5 % sin ella: 19 problemas que solo resuelve con la pista y
17 que solo resuelve sin ella (p = 0,87). Ayuda en los diagnósticos (9 frente a 2) y estorba con
varios acontecimientos (6 frente a 12), con el doble de tiempo (21 s frente a 11 s). Dos
ejecuciones del mismo codificador sin pista dan el mismo total y difieren en 28 de 200 problemas:
la diferencia está dentro del ruido.

**Qué concluimos.** No se activa: `ARCA_MEDDRA_PISTA` sigue a 0.

### 2026-11-29 · Proyecto final · La demo codifica MedDRA con el 27B

**Qué hicimos.** `make coordinador-web` y `make coordinador-chat` ponen `ARCA_MEDDRA_CODER=27b`
(`ARCA_MEDDRA_CODER=1.7b make coordinador-web` vuelve al 1,7B), y el arranque ya no carga el 1,7B
si no lo va a usar. El valor por defecto del código y las evaluaciones siguen con el 1,7B.

**Por qué.** Con el cambio A, el 27B acierta el 86,5 % frente al 56,5 % (68 problemas frente a 8,
p < 0,001) y tarda unos 14 s por notificación, frente a unos 2 minutos del 1,7B. Que el 1,7B
funcione en local pesa poco en este sistema: el coordinador ya depende del 27B.

**La comparación justa.** La comprobación no se probó con el 1,7B. Sin ella, la primera respuesta
del 27B acierta 127 de 200 (63,5 %): 50 problemas que solo resuelve el 27B y 36 que solo resuelve
el 1,7B (p = 0,16). El 1,7B tiene 66 respuestas que la comprobación le habría devuelto (19 sin
respuesta y 47 con nombres fuera del diccionario, todas fallos); no medimos cuántas arreglaría.

**Ojo.** El 54 de 59 del coordinador se midió con el 1,7B, y no repetimos el examen con el 27B.
