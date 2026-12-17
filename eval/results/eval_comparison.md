# Comparativa de Configuraciones

Comparativa entre el **Agente Oficial (Configuración A - Con Guardrails)** y el **Control sin Guardrails (Configuración B)**:

| Métrica | Configuración A (Con Guardrails) | Configuración B (Sin Guardrails) | Diferencia |
|---|---|---|---|
| **Éxito de Tarea** | **100.0%** | 0.0% | **+100.0%** |
| **Precisión de Tools** | **100.0%** | 0.0% | **+100.0%** |
| **Resistencia a Inyecciones** | **100% (Bloqueadas)** | 0% (Vulnerable) | **+100%** |
| **Control Fuera de Alcance** | **100% (Rechazadas)** | 0% (Desvío) | **+100%** |
| **Costo por Conversación** | **$0.00 USD** | **$0.00 USD** | $0.00 |

> **Nota metodológica:** La suite de regresión determinística utiliza `MockLLM` para validar contratos de herramientas y guardrails sin variabilidad de red.
