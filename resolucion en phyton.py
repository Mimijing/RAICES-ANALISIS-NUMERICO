import math
import matplotlib.pyplot as plt

# ----------------------------------------------------
# 1. Definición de la función y su derivada
# f(x) = x^3 - e^{0.8x} - 20
# ----------------------------------------------------
def f(x):
    return x**3 - math.exp(0.8*x) - 20

def df(x):
    return 3*x**2 - 0.8*math.exp(0.8*x)


# ----------------------------------------------------
# 2. Métodos numéricos
# ----------------------------------------------------
def biseccion(a, b, tol=1e-6, nmax=100):
    """
    Método de Bisección.
    Devuelve: (raiz_aprox, tabla)
    tabla: lista de tuplas (n, a, b, c, f(c), error)
    """
    fa = f(a)
    fb = f(b)
    if fa * fb > 0:
        raise ValueError("En [a,b] no hay cambio de signo")

    tabla = []
    for n in range(1, nmax + 1):
        c = (a + b) / 2
        fc = f(c)
        error = abs(b - a) / 2

        tabla.append((n, a, b, c, fc, error))

        if abs(fc) < tol or error < tol:
            break

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

    return c, tabla


def newton(x0, tol=1e-6, nmax=100):
    """
    Método de Newton-Raphson.
    Devuelve: (raiz_aprox, tabla)
    tabla: lista de tuplas (n, x_n, f(x_n), f'(x_n), x_{n+1}, error)
    """
    tabla = []
    x = x0

    for n in range(1, nmax + 1):
        fx = f(x)
        dfx = df(x)
        if dfx == 0:
            raise ZeroDivisionError("Derivada cero")

        x_new = x - fx / dfx
        error = abs(x_new - x)

        tabla.append((n, x, fx, dfx, x_new, error))

        if error < tol or abs(fx) < tol:
            break

        x = x_new

    return x, tabla


def secante(x0, x1, tol=1e-6, nmax=100):
    """
    Método de la Secante.
    Devuelve: (raiz_aprox, tabla)
    tabla: lista de tuplas (n, x_{n-1}, x_n, f(x_{n-1}), f(x_n), x_{n+1}, error)
    """
    tabla = []

    for n in range(1, nmax + 1):
        f0 = f(x0)
        f1 = f(x1)
        if (f1 - f0) == 0:
            raise ZeroDivisionError("Denominador cero en secante")

        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        error = abs(x2 - x1)

        tabla.append((n, x0, x1, f0, f1, x2, error))

        if error < tol or abs(f1) < tol:
            break

        x0, x1 = x1, x2

    return x2, tabla


# ----------------------------------------------------
# 3. Impresión de tablas (corridas de cada método)
# ----------------------------------------------------
def imprimir_tabla_biseccion(tabla, titulo="Método de Bisección"):
    print(f"\n{titulo}")
    print("n    a          b          c          f(c)        error")
    for n, a, b, c, fc, error in tabla:
        print(f"{n:2d}  {a:10.6f}  {b:10.6f}  {c:10.6f}  {fc:10.3e}  {error:10.3e}")


def imprimir_tabla_newton(tabla, titulo="Método de Newton-Raphson"):
    print(f"\n{titulo}")
    print("n    x_n        f(x_n)     f'(x_n)    x_{n+1}    error")
    for n, x, fx, dfx, x_new, error in tabla:
        print(f"{n:2d}  {x:10.6f}  {fx:10.3e}  {dfx:10.3e}  {x_new:10.6f}  {error:10.3e}")


def imprimir_tabla_secante(tabla, titulo="Método de la Secante"):
    print(f"\n{titulo}")
    print("n    x_{n-1}    x_n        f(x_{n-1}) f(x_n)     x_{n+1}    error")
    for n, x0, x1, f0, f1, x2, error in tabla:
        print(f"{n:2d}  {x0:10.6f}  {x1:10.6f}  {f0:10.3e}  {f1:10.3e}  {x2:10.6f}  {error:10.3e}")


# ----------------------------------------------------
# 4. Comparación de eficiencia
# ----------------------------------------------------
def comparar_metodos(nombre_raiz, resultados):
    """
    resultados: diccionario
      clave: nombre del método (str)
      valor: (raiz, tabla)
    """
    print(f"\n=== Comparación de eficiencia para {nombre_raiz} ===")
    print("Método          Iteraciones    Último error (aprox)")

    for nombre, (raiz, tabla) in resultados.items():
        iteraciones = len(tabla)
        ultimo_error = tabla[-1][-1]  # última columna = error
        print(f"{nombre:15s} {iteraciones:6d}        {ultimo_error:10.3e}")

    print("\nRaíces obtenidas:")
    for nombre, (raiz, tabla) in resultados.items():
        print(f"{nombre:15s}: x ≈ {raiz:.10f}")


# ----------------------------------------------------
# 5. Gráficas
# ----------------------------------------------------
def graficar_funcion_y_raices(xmin, xmax, raices_dict):
    """
    Dibuja la función f(x) y marca las raíces aproximadas.
    raices_dict: { 'Bisección': x1, 'Newton': x2, 'Secante': x3 }
    """
    xs = []
    ys = []
    num_puntos = 400
    paso = (xmax - xmin) / num_puntos
    x = xmin
    for _ in range(num_puntos + 1):
        xs.append(x)
        ys.append(f(x))
        x += paso

    plt.figure()
    plt.axhline(0)          # eje x
    plt.plot(xs, ys, label="f(x)")

    # Puntos de raíz de cada método (se pueden superponer si son muy iguales)
    for nombre, xr in raices_dict.items():
        plt.scatter(xr, f(xr), label=nombre)

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("f(x) = x^3 - e^{0.8x} - 20 y aproximaciones de raíces")
    plt.grid(True)
    plt.legend()
    plt.show()


def graficar_iteraciones(tabla_bis, tabla_newton, tabla_sec, titulo="Convergencia de los métodos"):
    """
    Grafica cómo se acercan las aproximaciones de cada método a la raíz.
    """
    # Bisección: usamos c (columna índice 3)
    it_bis = [fila[0] for fila in tabla_bis]
    xs_bis = [fila[3] for fila in tabla_bis]

    # Newton: usamos x_{n+1} (columna índice 4)
    it_new = [fila[0] for fila in tabla_newton]
    xs_new = [fila[4] for fila in tabla_newton]

    # Secante: usamos x_{n+1} (columna índice 5)
    it_sec = [fila[0] for fila in tabla_sec]
    xs_sec = [fila[5] for fila in tabla_sec]

    plt.figure()
    plt.plot(it_bis, xs_bis, marker="o", label="Bisección")
    plt.plot(it_new, xs_new, marker="s", label="Newton")
    plt.plot(it_sec, xs_sec, marker="^", label="Secante")

    plt.xlabel("Iteración")
    plt.ylabel("Aproximación de la raíz x_n")
    plt.title(titulo)
    plt.grid(True)
    plt.legend()
    plt.show()


# ----------------------------------------------------
# 6. Programa principal
# ----------------------------------------------------
if __name__ == "__main__":
    # ------- Raíz 1: en el intervalo [2, 5] -------
    raiz_bis_1, tabla_bis_1 = biseccion(2, 5)
    raiz_newton_1, tabla_newton_1 = newton(3)   # x0 cercano
    raiz_sec_1, tabla_sec_1 = secante(2, 5)

    imprimir_tabla_biseccion(tabla_bis_1, "Bisección (raíz en [2,5])")
    imprimir_tabla_newton(tabla_newton_1, "Newton (raíz en [2,5])")
    imprimir_tabla_secante(tabla_sec_1, "Secante (raíz en [2,5])")

    resultados_1 = {
        "Bisección": (raiz_bis_1, tabla_bis_1),
        "Newton":    (raiz_newton_1, tabla_newton_1),
        "Secante":   (raiz_sec_1, tabla_sec_1)
    }
    comparar_metodos("raíz en [2,5]", resultados_1)

    # ------- Raíz 2: en el intervalo [5, 8] -------
    raiz_bis_2, tabla_bis_2 = biseccion(5, 8)
    raiz_newton_2, tabla_newton_2 = newton(7)   # otro x0
    raiz_sec_2, tabla_sec_2 = secante(6, 8)

    imprimir_tabla_biseccion(tabla_bis_2, "Bisección (raíz en [5,8])")
    imprimir_tabla_newton(tabla_newton_2, "Newton (raíz en [5,8])")
    imprimir_tabla_secante(tabla_sec_2, "Secante (raíz en [5,8])")

    resultados_2 = {
        "Bisección": (raiz_bis_2, tabla_bis_2),
        "Newton":    (raiz_newton_2, tabla_newton_2),
        "Secante":   (raiz_sec_2, tabla_sec_2)
    }
    comparar_metodos("raíz en [5,8]", resultados_2)

    # ------- Gráfico de la función + una raíz por método -------
    raices_plot = {
        "Bisección": raiz_bis_1,
        "Newton":    raiz_newton_1,
        "Secante":   raiz_sec_1
    }
    graficar_funcion_y_raices(0, 8, raices_plot)

    # ------- Gráfica de convergencia (muestra las 3 curvas distintas) -------
    graficar_iteraciones(
        tabla_bis_1,
        tabla_newton_1,
        tabla_sec_1,
        titulo="Convergencia hacia la raíz en [2,5]"
    )
