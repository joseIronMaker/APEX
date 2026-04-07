// =============================================
//  Direccionales RC 1:10 - ROS 2 Serial Node
//  Comunicacion: UART via USB
//  Baudrate: 115200
//  Protocolo: 1 byte  L | R | H | 0
//
//  L = Direccional Izquierda  -> D2 + D3 parpadean
//  R = Direccional Derecha    -> D4 + D5 parpadean
//  H = Hazard (todos)         -> D2 + D3 + D4 + D5 parpadean
//  0 = Apagar todos
// =============================================

// --- Pines ---
const uint8_t LED_IZQ_F = 2;   // Izquierda Frente
const uint8_t LED_IZQ_T = 3;   // Izquierda Trasero
const uint8_t LED_DER_F = 4;   // Derecha Frente
const uint8_t LED_DER_T = 5;   // Derecha Trasero

// --- Config parpadeo ---
const uint16_t INTERVALO_MS = 500;   // 500ms ON / 500ms OFF (estandar vehicular)

// --- Estado (persistente hasta nuevo comando) ---
char  estadoActual = '0';
bool  ledEncendido = false;
unsigned long ultimoTick = 0;

// -----------------------------------------------
void setup() {
  Serial.begin(115200);

  pinMode(LED_IZQ_F, OUTPUT);
  pinMode(LED_IZQ_T, OUTPUT);
  pinMode(LED_DER_F, OUTPUT);
  pinMode(LED_DER_T, OUTPUT);

  apagarTodos();
}

// -----------------------------------------------
void loop() {
  // 1. Leer comando UART (cambia estado solo al recibir nuevo comando)
  if (Serial.available() > 0) {
    char cmd = (char)Serial.read();
    if (cmd == 'L' || cmd == 'R' || cmd == 'H' || cmd == '0') {
      estadoActual = cmd;
      ledEncendido = false;        // Reinicia ciclo de parpadeo limpiamente
      ultimoTick   = millis();
      apagarTodos();
    }
  }

  // 2. Parpadeo no bloqueante (continua hasta nuevo comando)
  if (estadoActual != '0') {
    if (millis() - ultimoTick >= INTERVALO_MS) {
      ultimoTick   = millis();
      ledEncendido = !ledEncendido;
      aplicarEstado();
    }
  }
}

// -----------------------------------------------
void aplicarEstado() {
  apagarTodos();

  if (!ledEncendido) return;   // Fase OFF del parpadeo

  switch (estadoActual) {
    case 'L':   // Izquierda
      digitalWrite(LED_IZQ_F, HIGH);
      digitalWrite(LED_IZQ_T, HIGH);
      break;

    case 'R':   // Derecha
      digitalWrite(LED_DER_F, HIGH);
      digitalWrite(LED_DER_T, HIGH);
      break;

    case 'H':   // Hazard - todos
      digitalWrite(LED_IZQ_F, HIGH);
      digitalWrite(LED_IZQ_T, HIGH);
      digitalWrite(LED_DER_F, HIGH);
      digitalWrite(LED_DER_T, HIGH);
      break;
  }
}

// -----------------------------------------------
void apagarTodos() {
  digitalWrite(LED_IZQ_F, LOW);
  digitalWrite(LED_IZQ_T, LOW);
  digitalWrite(LED_DER_F, LOW);
  digitalWrite(LED_DER_T, LOW);
}
