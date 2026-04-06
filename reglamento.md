# Categoría AutoModelCar

## Torneo Mexicano de Robótica

### Libro de Reglas, modalidad Presencial — Puebla, 2026

---

## 1. Introducción

El Torneo Mexicano de Robótica (TMR) es la competencia de robótica más importante de México que año con año reúne a estudiantes, profesores e investigadores. El objetivo principal es incentivar e impulsar la investigación y desarrollo de la robótica en México con miras a lograr un desarrollo integral de nivel internacional. Para lo anterior, el TMR incluye diferentes categorías de competición donde los equipos participantes ponen a prueba sus conocimientos y habilidades en la robótica.

Este año se abre nuevamente la categoría de vehículos a escala sin conductor donde se proponen varias tareas de conducción autónoma. En las dos primeras ediciones solo se permitieron los vehículos donados por la Universidad Libre de Berlín, con la finalidad de tener una plataforma estándar y tener así una evaluación más uniforme. Sin embargo, debido al interés que han mostrado diversos grupos de trabajo que no se vieron beneficiados con un vehículo a escala, este año se permitirán plataformas abiertas (vehículos a escala de construcción propia) bajo ciertas restricciones.

Los antecedentes directos del presente libro de reglas son el evento realizado en el mes de abril de 2017 en el IPN en la ciudad de México y las ediciones anteriores de la categoría AutoModelCar del Torneo Mexicano de Robótica. El presente documento pretende tomar las pruebas propuestas con adecuaciones mínimas y establecer el criterio de competencia que fortalezca la participación académica y estudiantil, así como el intercambio de experiencias en pro del desarrollo y capacitación de profesionales en esta área del conocimiento.

---

## 2. Sobre los vehículos

Se permite el uso tanto de vehículos AutoNOMOS, en cualquiera de sus versiones, como vehículos de construcción propia (plataformas abiertas) o cualquier otra plataforma, siempre y cuando se cumpla con las siguientes restricciones:

1. Los vehículos deben ser autónomos y contar con servovisión.
2. **Importante.** El vehículo debe ser una representación a escala 1:10 de un vehículo real. La forma a utilizar (sedán, hatchback, SUV, entre otros) es elección del equipo. No se permitirán vehículos que no cumplan con esta característica, como por ejemplo, bases móviles diferenciales u omnidireccionales.
3. Es obligatorio el uso de una cubierta o carcasa de modo que la apariencia del vehículo a escala sea similar a la de un vehículo real. No se permitirán vehículos sin carcasa.
4. Se puede utilizar cualquier tipo de sensor, pero todos los dispositivos deben estar montados en el robot dentro de la carcasa.
5. La única excepción a la regla anterior aplica exclusivamente para el uso de cámaras y sensores basados en visión, tales como cámaras RGB, cámaras estereoscópicas o cámaras de profundidad, los cuales podrán instalarse sobre el toldo del vehículo (ver ejemplo de AutoNOMOS). No obstante, estos dispositivos deberán mantenerse dentro de las dimensiones máximas permitidas del vehículo, sin excederlas en ningún caso.
6. **Importante.** El tamaño máximo deberá ser de **45 cm largo × 25 cm ancho × 25 cm alto** en toldo con un máximo de **45 cm en sensores**. Las dimensiones máximas se determinaron para ser consistentes con la competencia FIRA Autonomous Cars (https://firaworldcup.org/leagues/fira-challenges/autonomous-cars/). Aunque estas son las dimensiones máximas, se debe respetar el punto 2.
7. El comité local y la FMR no proveen infraestructura para el procesamiento externo por lo que los dispositivos requeridos y la comunicación inalámbrica serán completamente responsabilidad del equipo.

Los vehículos deben cumplir con todas las restricciones anteriores. **Si un punto no se cumple, el equipo no podrá participar.**

### 2.1. Los vehículos AutoNOMOS

Las especificaciones de los vehículos AutoNOMOS, en sus versiones 1, 2 y 3 desarrollados por el equipo del Prof. Raúl Rojas en la Freie Universität Berlin, se describen en la siguiente liga: https://github.com/AutoModelCar/AutoModelCarWiki/wiki

En ediciones anteriores no se permitían modificaciones de ningún tipo al hardware de estos vehículos; sin embargo, en esta edición del TMR se permitirá cualquier modificación siempre y cuando el vehículo resultante no exceda los 45×25×25 cm (largo, ancho y alto). Además, los sensores externos como lo son cámaras no deberán exceder los 45 cm de altura y las proporciones se mantengan en un margen razonable, considerando que los vehículos deben representar autos reales a escala.

---

## 3. Sobre la arena

### 3.1. Pista de pruebas

El desarrollo de las pruebas de conducción autónoma se realiza sobre una superficie de rodamiento consistente en una carpeta de material plástico artificial de **12 × 8 m**, de color negro. Debe anticiparse cierto nivel de brillo o reflexión de la superficie de competencia. Sobre la carpeta plástica se definen las líneas blancas correspondientes a los carriles que se muestran mediante impresión o cinta plastificada (de aislar).

Especificaciones de la pista:

- **Ancho de cada carril:** 40 cm
- **Ancho de cada auto:** 20 cm
- **Radio externo de las curvas:** 1.8 m
- **Radio interno:** 1.0 m
- **Radio línea punteada:** 1.4 m

El circuito posee dos intersecciones en la parte central, donde los vehículos deberán ser capaces de detectar y evitar colisiones con otros vehículos que circulen por la pista (para las pruebas de navegación con obstáculos). El circuito que se use en la competencia podrá tener variaciones con respecto a esta descripción.

### 3.2. Zona de estacionamiento

Habrá una zona en la pista para las pruebas de estacionamiento **en batería**. La banqueta será delimitada por "paredes" con altura suficiente para que pueda ser detectada por los sensores del robot. El espacio para estacionarse estará delimitado por otros vehículos y no solo por paredes. Para este fin, se utilizarán los vehículos de otros equipos.

- **Máxima longitud permitida del espacio:** 60 cm
- **Ancho del espacio:** 30 cm

### 3.3. Sobre la ambientación y objetos móviles

Dependiendo del presupuesto disponible y/o patrocinios, eventualmente se podrá contar con ambientación dentro y/o alrededor de la pista de prueba, que simule objetos reales (edificios, comercios, árboles, etc.) que forman parte del entorno de navegación de un automóvil real. La intención a futuro es convertir la pista de pruebas en un modelo a escala 1:10 donde se incorporen paulatinamente las condiciones reales similares a las que un vehículo escala 1:1 se pudiese encontrar en su entorno normal de operación.

En cuanto a los obstáculos, se utilizarán los vehículos a escala de otros equipos, tanto para la prueba de navegación con obstáculos estáticos, como la prueba con obstáculos en movimiento. Para la prueba de navegación con obstáculos en movimiento, los vehículos utilizados como obstáculos deberán ser teleoperados por el equipo, por lo que **es obligatorio que los vehículos participantes cuenten con capacidad de teleoperación**.

---

## 4. Reglas

Todas las pruebas se llevarán a cabo dentro de la pista bajo las siguientes reglas:

1. Bajo ninguna circunstancia se permitirá el control del automóvil por algún miembro de equipo. **La navegación debe ser autónoma** y la única ocasión en la que el equipo podrá intervenir es cuando se prepare el arranque inicial del vehículo o cuando se tenga que detener el mismo, ya sea debido a alguna colisión o porque el juez solicite un paro de emergencia.
2. Una vez que el automóvil arranque, ningún miembro del equipo participante podrá controlar al vehículo mediante joystick, dispositivo móvil o computadora. Un miembro del equipo participante deberá ser asignado como el **"piloto"** y por lo tanto solo él podrá accionar los controles correspondientes para el arranque y el paro. El resto de los miembros deberá tener las manos libres a la vista del juez. De igual forma, el equipo de jueces podrá solicitar suscribirse a algún mecanismo de monitoreo de tópicos del automóvil del equipo, o incluso grabar rosbags, o algún otro tipo de registro de datos. Esto con la finalidad de verificar que no exista un control remoto del vehículo, pero también ayudaría a los equipos a recolectar datos en competencia que pudiesen utilizarse después para afinar los métodos implementados.
3. En la pista solo se permitirá la presencia de un juez durante cualquiera de las pruebas. El juez tiene la autoridad para dar por terminada la prueba, en caso de que estime que el vehículo no cumpla con las reglas aquí estipuladas o que considere algún tipo de riesgo.
4. Las pruebas se ejecutarán una a la vez y solo un equipo podrá ocupar la pista, a menos que se requiera la participación simultánea de otro equipo. Los demás equipos deberán esperar en la cola de participación y fuera de la arena en todo momento. Aquellas pruebas que impliquen la participación simultánea de más de un equipo se realizarán con la misma mecánica.
5. Se realizarán **tres intentos por prueba**.
6. Los miembros del equipo podrán ingresar a la arena únicamente antes del inicio de la prueba, para colocar al automóvil o realizar ajustes (previamente autorizados por el juez), y posterior a que la prueba se ha dado por terminada. Solo podrán ingresar aquellos miembros del equipo que cuenten con inscripción y lugar en mesa de trabajo, es decir, los mentores deberán permanecer fuera de la arena.
7. La pose inicial del automóvil (posición y dirección) será determinada por el comité técnico y podrá ser diferente para cada auto. Esta pose inicial se notificará al equipo en el momento de iniciar su prueba.
8. Si el automóvil participante choca contra algún objeto, persona, automóvil o ambientación dentro o fuera de la pista, la prueba se dará por terminada inmediatamente.
9. Si el automóvil pierde el control de manera abrupta, se impacta u ocasiona cualquier otro tipo de accidente, el equipo podrá quedar descalificado a criterio de los jueces, por ello es de vital importancia que el equipo participante siempre se encuentre alerta del estado del automóvil y que verifique que el mismo se pueda detener en cualquier momento.
10. Cuando la prueba requiera el uso de otros vehículos como obstáculos, no se permitirá ninguna modificación a dichos vehículos. Por ejemplo, no está permitido colocar cajas, hojas de papel u algún otro material con el objetivo de aumentar la visibilidad de los obstáculos.
11. Los equipos deberán llevar cargadas sus baterías al momento de ejecutar una prueba, esto es, no debe haber equipo de recarga de baterías al momento de efectuar la prueba y aquellas baterías cargadas que no se utilicen durante la misma deberán ser almacenadas en bolsas de seguridad de acuerdo al tipo de batería.
12. Queda estrictamente prohibido realizar pruebas fuera de la pista a excepción de aquellas realizadas por los equipos en sus mesas de trabajo y bajo su propia responsabilidad. Antes de la competencia se tendrán tiempos asignados para que los equipos realicen sesiones de prueba, por lo que durante la competencia a excepción del equipo participante en turno, los equipos en la lista de espera para entrar a la arena no podrán encender cualquier tipo de aparato que pueda causar interferencia en las comunicaciones del resto de autos que se encuentran compitiendo dentro de la arena.
13. Al inicio de cada prueba, todos los equipos deberán colocar sus vehículos en las zonas designadas por la organización. Una vez colocados, no se permitirá ningún tipo de manipulación física sobre los vehículos hasta que haya finalizado la prueba y se autorice su retiro. Además, los vehículos solo podrán ser utilizados cuando sea el turno oficial de su respectivo equipo en la competencia. Cualquier uso del vehículo fuera de su turno será motivo de sanción.

---

## 5. Pruebas

Existen cuatro pruebas en el mismo circuito que implican diferentes niveles de dificultad:

### Prueba 1: Reconocimiento de señales de tránsito

Consiste en cubrir el circuito de inicio a fin sin abandonar el carril correspondiente. La prueba podrá iniciar de manera aleatoria, ya sea en el carril interno o en el carril externo del circuito.

A lo largo del recorrido se colocarán de manera aleatoria un total de **10 elementos**, correspondientes a **5 señalamientos de tránsito** y **5 cruces peatonales**, distribuidos en distintas secciones del circuito.

El vehículo deberá detectar y responder correctamente a cada uno de estos elementos. En el caso de las señales de alto y cruces peatonales, deberá detenerse completamente a una distancia no mayor a **30 cm** durante al menos **cinco segundos** antes de continuar su marcha.

Para que la prueba sea considerada como aprobada, el vehículo deberá cumplir correctamente con al menos **3 elementos de cada tipo** (3 señalamientos y 3 cruces peatonales). En caso de no cumplir con este criterio, la prueba se considerará fallida, se asignará puntuación nula y no será tomada en cuenta dentro del sistema de ranking por tiempo o distancia.

### Prueba 2: Navegación Autónoma con Obstáculos

Consiste en cubrir el circuito con tres obstáculos estáticos en la pista. Estos obstáculos serán los vehículos de otros equipos colocados aleatoriamente a lo largo del circuito. De manera aleatoria, un vehículo será posicionado en contraflujo a un costado de un obstáculo estático. Un operador moverá el vehículo en contraflujo cuando el participante se aproxime a ejecutar la maniobra de rebase.

### Prueba 3: Navegación Autónoma con Obstáculos en Movimiento

Consiste en cubrir el circuito con **un obstáculo estático y dos obstáculos móviles**, distribuidos de la siguiente manera:

1. **Primer obstáculo (móvil):** Se encuentra en la **recta inicial** del circuito. Este obstáculo se moverá a una velocidad suficientemente baja para que el vehículo participante pueda ejecutar la maniobra de rebase.
2. **Segundo obstáculo (estático) + vehículo en contraflujo:** Se encuentra en la **segunda recta** del circuito. A un costado de este obstáculo estático se posicionará un **vehículo en contraflujo**, el cual será operado por un teleoperador y **se moverá para dar el paso** cuando el vehículo participante se aproxime a ejecutar la maniobra de rebase.
3. **Tercer obstáculo (móvil):** Se colocará de manera **aleatoria** en algún punto de la pista, **respetando siempre que esté ubicado en una recta** (no en curva). Este obstáculo también se moverá a una velocidad suficientemente baja para permitir el rebase.

El vehículo del equipo participante deberá ejecutar las maniobras de rebase correspondientes en cada caso.

### Prueba 4: Estacionamiento Autónomo

Consiste en hacer que el vehículo pueda estacionarse en la zona designada. Se arrancará el vehículo a un metro de distancia, aproximadamente, del espacio para estacionarse. Esta posición inicial estará sobre el carril de circulación. La posición y orientación inicial tendrán una ligera variación aleatoria para todos los equipos. El vehículo podrá utilizar todo el espacio y maniobras necesarias para estacionarse.

### Tiempo e intentos

Cada equipo dispondrá de **15 minutos** para realizar sus pruebas. Durante este periodo, el equipo podrá efectuar múltiples intentos; sin embargo, deberá anunciar previamente cuál intento desea que sea considerado para puntuación, hasta un máximo de **tres intentos válidos**. Al finalizar, se calculará la puntuación final tomando el **promedio de los dos mejores intentos** válidos registrados dentro del tiempo asignado.

### 5.1. Presentación del póster

Consiste en presentar un póster con la descripción del equipo, características del hardware, descripción de los métodos utilizados, resultados obtenidos y demás información que el equipo considere relevante. El cartel deberá tener un tamaño **A1** y deberá ser presentado en el lugar y hora que el comité organizador designe al principio de la competencia. **La presentación del póster no otorga puntos pero es obligatoria para la participación en las demás pruebas.**

---

## 6. Sistema de puntuación

Los principios para establecer la puntuación que un equipo alcanza serán simples:

- Quien concluye el circuito exitosamente en las pruebas 1, 2 y 3, obtiene mayor puntuación que quien no lo termina.
- Los equipos que concluyen exitosamente una prueba se ordenarán de acuerdo al tiempo que requirieron para cubrir el circuito, en orden ascendente.
- Se aplicarán **penalizaciones en tiempo** que se sumarán al tiempo total requerido por el equipo para concluir la prueba (ver sección 6.3).
- Se aplicarán **penalizaciones en distancia** que se restarán a la distancia total recorrida por el vehículo (ver sección 6.3).
- Se aplicarán **recompensas en tiempo** que se restarán al tiempo total requerido por el equipo (ver sección 6.2).
- Los equipos que no concluyen la prueba se ordenarán de acuerdo a la distancia del trayecto recorrido, restando las penalizaciones de distancia y restando **3 metros por cada minuto de sanciones acumulado**. Por ejemplo, si alguien recorrió 9 metros en tres minutos, tiene un minuto de sanciones acumuladas y tiene 2 metros de penalizaciones, se le asignará un recorrido total de 4 metros.
- Si dos equipos recorren la misma distancia, se ordenarán por el tiempo de recorrido.
- En la prueba de estacionamiento autónomo, se ordenará a los equipos de acuerdo al tiempo final requerido para concluir exitosamente la prueba, luego de aplicar sanciones. Quien no logra estacionarse recibirá puntuación nula. Se considerará como exitosa la prueba si el vehículo queda estacionado dentro del espacio identificado como "Área permitida".

### 6.1. Puntuación por prueba

Se otorgarán puntos por cada una de las pruebas de acuerdo a la posición ocupada en la lista de tiempos y distancias:

| Lugar | 1  | 2  | 3  | 4  | 5  | 6  | 7  | 8  | 9  | 10 | 11 | 12 en adelante |
|-------|----|----|----|----|----|----|----|----|----|----|----|----|
| Puntos | 50 | 45 | 40 | 35 | 30 | 25 | 20 | 15 | 10 | 5  | 3  | 1  |

Si un equipo no participa en una prueba, obtendrá **cero puntos** en la misma.

### 6.2. Recompensas

| Causa | Recompensa |
|-------|------------|
| Encender las luces intermitentes al detenerse junto a la señal de alto. | 5 segundos |

### 6.3. Sanciones

| Causa | Penalización |
|-------|-------------|
| Salir del carril parcialmente, regresando en menos de 5 segundos. | 5 segundos |
| Salir completamente del carril, regresando en menos de 5 segundos. | 10 segundos |
| Salir (total o parcialmente) y tardar más de 5 segundos en regresar al carril. | 20 segundos |
| Tocar un obstáculo estático o móvil. | 30 segundos |
| Salir del carril (total o parcialmente) y no regresar en 30 segundos. | 30 segundos y conclusión de la prueba |
| Tocar un obstáculo durante la prueba de estacionamiento. | 10 segundos |
| No detenerse junto a la señal de alto en la prueba de reconocimiento de señales de tránsito. | 5 metros |
| No usar las direccionales en cada cambio de carril en las pruebas 2 y 3. | 1 metro (por cada falta de uso) |
| Usar las direccionales incorrectamente en las pruebas 2 y 3. | 1 metro (por cada uso incorrecto) |

### 6.4. Puntuación Final

Los puntos obtenidos en cada prueba se multiplicarán por un factor de ponderación asociado a cada prueba:

| Prueba | Factor de ponderación |
|--------|----------------------|
| Reconocimiento de señales de tránsito | 1.0 |
| Navegación con obstáculos estáticos | 1.5 |
| Navegación con obstáculos en movimiento | 2.0 |
| Estacionamiento | 1.0 |

La puntuación total será la suma de cada prueba por su factor de ponderación.

### 6.5. Criterios de desempate

En el caso del primer, segundo y tercer lugares generales de la categoría:

1. **Primer criterio:** Se designará como ganador a aquel que tenga la mayor suma de factores de peso de las pruebas donde participó obteniendo puntuaciones mayores a cero (en función del grado de dificultad de las pruebas en las que participó).
2. **Segundo criterio:** Se designará como ganador al equipo que recibió el menor número de penalizaciones de tiempo.
3. **Tercer criterio:** El menor número de penalizaciones de distancia.
4. **Cuarto criterio:** El número de pruebas individuales en las que se participó y se obtuvo puntuación positiva.

Si el empate persiste después de aplicar todos los criterios anteriores, se acreditará el mismo lugar a los equipos que se mantengan en la misma posición y se declararán vacantes los lugares que ocuparían en caso de que no hubiera empate.

---

## 7. Contacto

Cualquier duda o aclaración favor de dirigirla vía email a:

**Dr. Javier Saldivar Pérez**
javier.saldivarp@uaz.edu.mx

---

---

## 8. Notas aclaratorias

Las siguientes notas buscan aclarar dudas frecuentes sobre la interpretación de las reglas.

### Sobre el sentido de circulación

El reglamento no establece un sentido fijo de circulación (horario o antihorario). La pose inicial (posición y dirección) es determinada por el comité técnico y puede ser diferente para cada equipo y para cada prueba. El sentido se notifica al equipo en el momento de iniciar su prueba, por lo que **los vehículos deben estar preparados para navegar en ambos sentidos**.

### Sobre el carril de circulación por prueba

- **Prueba 1 (Reconocimiento de señales de tránsito):** El vehículo navega en un solo carril durante todo el recorrido. El carril (interno o externo) se asigna aleatoriamente. **No hay obstáculos ni cambio de carril** en esta prueba. El vehículo solo debe detenerse ante señales de alto y cruces peatonales, y continuar su marcha después de 5 segundos.
- **Prueba 2 (Navegación con obstáculos estáticos):** El vehículo circula por su carril asignado y **únicamente cambia de carril para ejecutar maniobras de rebase** al encontrarse con obstáculos. Después de cada rebase, debe **reincorporarse a su carril original**. Es obligatorio el uso de direccionales en cada cambio de carril.
- **Prueba 3 (Navegación con obstáculos en movimiento):** Mismo criterio que la Prueba 2. El vehículo se mantiene en su carril y solo lo abandona para rebasar obstáculos (estáticos o en movimiento), reincorporándose después. Es obligatorio el uso de direccionales en cada cambio de carril.
- **Prueba 4 (Estacionamiento autónomo):** No aplica navegación por carriles. El vehículo parte desde el carril de circulación y ejecuta la maniobra de estacionamiento en el espacio designado, pudiendo utilizar todo el espacio y maniobras necesarias.

### Sobre las señales de tránsito y cruces peatonales

Las señales de tránsito y los cruces peatonales **aplican exclusivamente en la Prueba 1**. No se utilizan en las pruebas 2, 3 ni 4. Se colocan 10 elementos en total (5 señalamientos y 5 cruces peatonales) distribuidos aleatoriamente en el circuito. El vehículo debe responder correctamente a un mínimo de 3 de cada tipo para aprobar la prueba.

### Sobre los vehículos en contraflujo

Los vehículos en contraflujo **no son el vehículo participante**, sino obstáculos operados por teleoperadores que circulan en sentido contrario al del participante. Su propósito es simular tráfico en sentido opuesto que dificulta las maniobras de rebase. Estos vehículos en contraflujo aparecen en las Pruebas 2 y 3, y son operados para moverse o ceder el paso cuando el participante se aproxima a ejecutar el rebase.

---

### Créditos

El formato, textos y estructura del presente documento se basó en el reglamento para el Torneo Mexicano de Robótica 2018 elaborado por el Dr. José Martínez Carranza y el Dr. Enrique Sucar Succar, y en los reglamentos de ediciones anteriores de esta misma competencia.