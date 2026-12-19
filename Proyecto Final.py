import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd


class RegistroJugador:
    def __init__(self, nombre, puntaje, tiempo_seg, rondas_ganadas):
        self.nombre = nombre
        self.puntaje = puntaje
        self.tiempo_seg = tiempo_seg
        self.rondas_ganadas = rondas_ganadas

    def clasificar_nivel(self):
        if self.puntaje >= 85:
            return "Experto"
        elif self.puntaje >= 60:
            return "Intermedio"
        return "Principiante"

    def a_diccionario(self):
        return {
            "nombre": self.nombre,
            "puntaje": self.puntaje,
            "tiempo_seg": self.tiempo_seg,
            "rondas_ganadas": self.rondas_ganadas,
            "nivel": self.clasificar_nivel(),
        }


def crear_datos_ejemplo():
    return [
        RegistroJugador("Ana", 92, 45.5, 8),
        RegistroJugador("Luis", 55, 62.0, 3),
        RegistroJugador("Sofi", 78, 50.2, 6),
        RegistroJugador("Mateo", 88, 41.0, 7),
        RegistroJugador("Valeria", 64, 58.3, 5),
    ]


def analizar_con_numpy(registros):
    puntajes = np.array([r.puntaje for r in registros], dtype=float)
    tiempos = np.array([r.tiempo_seg for r in registros], dtype=float)

    promedio_puntaje = float(np.mean(puntajes))
    mediana_puntaje = float(np.median(puntajes))
    min_puntaje = float(np.min(puntajes))
    max_puntaje = float(np.max(puntajes))
    promedio_tiempo = float(np.mean(tiempos))

    aprobados = np.sum(puntajes >= 60)
    prob_aprobado = float(aprobados / len(puntajes))

    return {
        "promedio_puntaje": round(promedio_puntaje, 2),
        "mediana_puntaje": round(mediana_puntaje, 2),
        "min_puntaje": round(min_puntaje, 2),
        "max_puntaje": round(max_puntaje, 2),
        "promedio_tiempo": round(promedio_tiempo, 2),
        "probabilidad_nivel_intermedio_o_mas": round(prob_aprobado * 100, 1),
    }


def evaluar_modelo_simple(df, umbral=70):
    """
    Simula un clasificador sencillo:
    - Predice 'Aprobado' si el puntaje >= umbral.
    - Calcula la accuracy comparando contra la etiqueta real ('nivel').
    """
    etiquetas_reales = df["nivel"].apply(lambda n: 1 if n != "Principiante" else 0)
    predicciones = df["puntaje"].apply(lambda p: 1 if p >= umbral else 0)

    aciertos = int((etiquetas_reales == predicciones).sum())
    accuracy = aciertos / len(df)
    return round(accuracy * 100, 1)


def guardar_archivos(df, resumen):
    ruta_csv = Path("resultados_jugadores.csv")
    ruta_json = Path("resumen_analisis.json")

    df.to_csv(ruta_csv, index=False, encoding="utf-8")
    with open(ruta_json, "w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, indent=2, ensure_ascii=False)

    print(f"\nArchivos guardados: {ruta_csv} y {ruta_json}")


def main():
    registros = crear_datos_ejemplo()

    print("=== ANALIZADOR DE DATOS DE IA BÁSICA ===")
    while True:
        opcion = input("\n¿Quieres agregar un nuevo jugador? (s/n): ").strip().lower()
        if opcion == "n":
            break
        elif opcion == "s":
            try:
                nombre = input("Nombre: ").strip()
                puntaje = float(input("Puntaje (0-100): "))
                tiempo = float(input("Tiempo en segundos: "))
                rondas = int(input("Rondas ganadas: "))
                registros.append(RegistroJugador(nombre, puntaje, tiempo, rondas))
                print(f"Jugador '{nombre}' agregado correctamente.")
            except ValueError:
                print("Error: ingresa valores numéricos válidos para puntaje, tiempo y rondas.")
        else:
            print("Opción no válida. Escribe 's' o 'n'.")

    datos_dict = [r.a_diccionario() for r in registros]
    df = pd.DataFrame(datos_dict)

    df_ordenado = df.sort_values(by="puntaje", ascending=False)

    print("\n--- TABLA DE RESULTADOS (pandas) ---")
    print(df_ordenado.to_string(index=False))

    # Análisis con NumPy
    resumen_stats = analizar_con_numpy(registros)
    accuracy = evaluar_modelo_simple(df, umbral=60)
    resumen_stats["accuracy_clasificador"] = accuracy

    print("\n--- RESUMEN ESTADÍSTICO (NumPy & Matemáticas) ---")
    for clave, valor in resumen_stats.items():
        print(f"- {clave}: {valor}")

    guardar_archivos(df_ordenado, resumen_stats)

if __name__ == "__main__":
    main()