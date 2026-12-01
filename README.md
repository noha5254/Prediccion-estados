# Predicción de los Estados de un Sistema No Lineal: PINN frente a NN Convencional

[![Abrir en Google Colab (Drive)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1PMnSghhoOvjjwu46vvgdIlHjEWqqeRWW?usp=sharing)
[![Abrir desde GitHub en Colab](https://img.shields.io/badge/Colab-Desde%20GitHub-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/noha5254/Prediccion-estados/blob/main/prediccion_nn_vs_pinn.ipynb)

**Curso:** Fundamentos de Ciencias de Sistemas — Proyecto Final  
**Repositorio:** [github.com/noha5254/Prediccion-estados](https://github.com/noha5254/Prediccion-estados)

Implementación completa, reproducible y autocontenida en **PyTorch**, **SciPy**, **NumPy**, **Pandas** y **Matplotlib** para comparar el desempeño de una **Red Neuronal Convencional (`NN`)** frente a una **Red Neuronal Informada por la Física (`PINN`)** en la interpolación y extrapolación temporal de un sistema dinámico no lineal a partir de observaciones escasas y ruidosas.

---

## 1. Sistema Dinámico Seleccionado: Depredador-Presa de Rosenzweig-MacArthur (Anexo E)

El estudio se desarrolla sobre el modelo ecológico de interacción depredador-presa con crecimiento logístico de las presas y respuesta funcional saturante de **Holling tipo II**:

$$\frac{d\mathbf{x}}{dt} = f(\mathbf{x}, t; p), \qquad \mathbf{x}(0) = \mathbf{x}_0, \qquad \mathbf{x}(t) = \begin{bmatrix} x_1(t) \\ x_2(t) \end{bmatrix} \in \mathbb{R}^2$$

$$\begin{aligned}
\frac{dx_1}{dt} &= r x_1 \left(1 - \frac{x_1}{K}\right) - \frac{a x_1 x_2}{1 + a h x_1} \\
\frac{dx_2}{dt} &= \frac{e a x_1 x_2}{1 + a h x_1} - m x_2
\end{aligned}$$

* **Variables de estado:** $x_1(t)$ representa la densidad de presas $[\text{presas/ha}]$ y $x_2(t)$ la densidad de depredadores $[\text{depredadores/ha}]$.
* **Parámetros biológicos:** $r = 0.80\ \text{mes}^{-1}$, $K = 80.0\ \text{presas/ha}$, $a = 0.05\ \text{ha}/(\text{depredador}\cdot\text{mes})$, $h = 0.25\ \text{mes/presa}$, $e = 0.40\ \text{depredadores/presa}$ y $m = 0.30\ \text{mes}^{-1}$.
* **Condición inicial y horizonte:** $\mathbf{x}_0 = [35.0, 6.0]^\top$ sobre $t \in [0, T]$ con $T = 40.0\ \text{meses}$ (zona de interpolación $[0, 20]$ y zona de extrapolación de datos $(20, 40]$).
* **Datos ruidosos:** $N$ observaciones equiespaciadas en $[0, T/2]$ contaminadas con ruido gaussiano $\eta_{i,k} \sim \mathcal{N}(0, (0.02 A_k)^2)$, donde $A_k$ es la amplitud de cada estado en $[0, T]$.

---

## 2. Formulación de las Redes Neuronales y Experimentos

Ambas redes comparten exactamente la misma arquitectura MLP (`1 -> 48 -> 48 -> 48 -> 2` con activaciones suaves `Tanh`), idéntica inicialización de pesos (`copy.deepcopy`), semilla global determinista (`SEED = 42`), optimizador `Adam` con planificador `CosineAnnealingLR` y `3000` épocas de entrenamiento:

* **Pérdida de la Red Convencional (`NN`):**
  $$\mathcal{L}_{NN}(\theta) = \frac{1}{N}\sum_{i=1}^{N} \|\hat{\mathbf{x}}(t_i; \theta) - \mathbf{x}_i^{\text{obs}}\|^2 + \lambda_0 \|\hat{\mathbf{x}}(0; \theta) - \mathbf{x}_0\|^2$$

* **Pérdida de la Red Informada por la Física (`PINN`):**
  $$\mathcal{L}_{PINN}(\theta) = \mathcal{L}_{NN}(\theta) + \frac{\lambda_f}{M}\sum_{j=1}^{M} \left\|\frac{d\hat{\mathbf{x}}}{dt}(t_j; \theta) - f(\hat{\mathbf{x}}(t_j; \theta), t_j; p)\right\|^2$$

donde $\frac{d\hat{\mathbf{x}}}{dt}$ se calcula por diferenciación automática (`torch.autograd.grad` con `create_graph=True`) aplicando explícitamente la regla de la cadena sobre las variables normalizadas, con $\lambda_0 = 2.0$, $\lambda_f = 20.0$ y $M = 250$ puntos de colocación.

El cuaderno ejecuta secuencialmente los **5 experimentos del estudio** y evalúa el error cuadrático medio normalizado por amplitud ($\epsilon_k$):
1. **Experimento 1:** Extrapolación temporal en $(T/2, T]$ con $N = 20$ y $M = 250$.
2. **Experimento 2:** Sensibilidad a la cantidad de datos $N \in \{5, 10, 20, 50\}$ en interpolación y extrapolación.
3. **Experimento 3:** Papel del dominio de colocación (`PINN_local` en $[0, T/2]$ frente a `PINN_global` en $[0, T]$).
4. **Experimento 4:** Degradación del error según el horizonte de predicción $H \in \{T/8, T/4, T/2\}$ sin reentrenar.
5. **Experimento 5:** Análisis comparativo del costo computacional y sobrecosto del grafo de diferenciación automática.

---

## 3. Guía de Ejecución (Nube y Local)

### Opción A: Ejecución en Google Colab (Recomendada — Sin instalación)
1. Abre el cuaderno mediante el enlace directo en modo lectura:  
   👉 **[Abrir cuaderno en Google Colab](https://colab.research.google.com/drive/1PMnSghhoOvjjwu46vvgdIlHjEWqqeRWW?usp=sharing)** *(o usa la insignia de GitHub en la parte superior)*.
   > *Nota:* Aunque el enlace está configurado como **solo lectura** para proteger el archivo original, cualquier usuario puede ejecutar todas las celdas de forma aislada en su propia sesión temporal de Colab (y guardar una copia en su Drive si lo desea).
2. En el menú superior selecciona **Entorno de ejecución $\rightarrow$ Ejecutar todas** (`Runtime -> Run all`).
3. El cuaderno es **100 % autocontenido** (no requiere montar Google Drive ni instalar paquetes adicionales, ya que Colab incluye todas las librerías preinstaladas), genera automáticamente las carpetas `figures/` y `results/`, y descarga al final el archivo comprimido `resultados_proyecto.zip`.

---

### Opción B: Ejecución en Entorno Local (VS Code / Jupyter)

#### 1. Dependencias necesarias
Para ejecutar el cuaderno localmente en Python ($\ge 3.9$) se requieren las siguientes librerías:
* `numpy`: Operaciones vectoriales y generación de ruido gaussiano.
* `scipy`: Integración numérica de alta precisión (`solve_ivp` con método `DOP853`).
* `torch`: Construcción de las redes neuronales (`MLP`), entrenamiento y diferenciación automática (`autograd`).
* `matplotlib`: Generación de gráficas científicas en alta resolución (`300 dpi`).
* `pandas`: Estructuración y exportación de métricas en formato `.csv` y `.md`.
* `tabulate`: Dependencia requerida por `pandas` para exportar las tablas a Markdown (`.to_markdown()`).
* `ipykernel` / `jupyter`: Motor para ejecutar notebooks `.ipynb` en VS Code o navegador.

#### 2. Clonar e instalar dependencias
Abre una terminal (PowerShell, CMD o Bash) y ejecuta:

```bash
# 1. Clonar el repositorio
git clone https://github.com/noha5254/Prediccion-estados.git
cd Prediccion-estados

# 2. (Opcional recomendado) Crear y activar un entorno virtual
python -m venv venv
# En Windows:
venv\Scripts\activate
# En Linux / macOS:
source venv/bin/activate

# 3. Instalar todas las dependencias necesarias
pip install numpy scipy pandas matplotlib torch tabulate jupyter ipykernel
```
*(Si el repositorio incluye `requirements.txt`, también puedes instalarlas mediante `pip install -r requirements.txt`).*

#### 3. Ejecutar el notebook
* **Desde Visual Studio Code:** Abre la carpeta `Prediccion-estados`, abre el archivo `prediccion_nn_vs_pinn.ipynb`, selecciona el intérprete de Python donde instalaste las librerías en la esquina superior derecha (**Select Kernel**) y haz clic en **Run All**.
* **Desde navegador web:** Ejecuta `jupyter notebook prediccion_nn_vs_pinn.ipynb` en la terminal y selecciona **Kernel $\rightarrow$ Restart & Run All**.

---

## 4. Estructura del Repositorio

```text
Prediccion-estados/
├── README.md                    # Documentación general, ecuaciones y guía de ejecución
├── prediccion_nn_vs_pinn.ipynb  # Cuaderno principal con el código y los 5 experimentos
├── figures/                     # Gráficas generadas automáticamente (.png a 300 dpi)
│   ├── 01_solucion_referencia_y_fase.png
│   ├── 02_exp1_extrapolacion_N20.png
│   ├── 03_exp2_sensibilidad_N.png
│   ├── 04_exp3_colocacion_local_vs_global.png
│   ├── 05_exp4_horizonte_prediccion.png
│   └── 06_exp5_tiempos_entrenamiento.png
└── results/                     # Tablas de métricas y tiempos exportadas (.csv y .md)
    ├── exp1_metricas_N20.csv / .md
    ├── exp2_cantidad_datos.csv / .md
    ├── exp3_papel_colocacion.csv / .md
    ├── exp4_horizonte_prediccion.csv / .md
    └── exp5_costo_computacional.csv / .md
```