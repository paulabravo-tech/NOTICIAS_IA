"""
Agente diario de HERRAMIENTAS DE IA -> Telegram.
Cada dia: nuevas herramientas, funciones o usos practicos de IA, con un tip de como usarlas.

Uso:
    python noticias_herramientas.py --hola   # solo envia un mensaje de prueba a Telegram
    python noticias_herramientas.py --seco   # lee fuentes y Gemini elige, pero lo IMPRIME (no envia)
    python noticias_herramientas.py          # flujo completo, envia a Telegram

Variables de entorno necesarias:
    TELEGRAM_TOKEN, TELEGRAM_CHAT_ID      (siempre)
    GEMINI_API_KEY                        (--seco y flujo completo)
    GEMINI_MODEL                          (opcional, por defecto gemini-3.5-flash-lite)
"""

import calendar
import html
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone

import feedparser
import requests

# ---------------------------------------------------------------------------
# Configuracion
# ---------------------------------------------------------------------------

# Si alguna fuente falla o cambia de direccion, el programa la omite.
# Para agregar o quitar fuentes, edita esta lista.
FEEDS = {
    "Product Hunt IA": "https://www.producthunt.com/feed?category=artificial-intelligence",
    "Hacker News (Show HN IA)": "https://hnrss.org/show?q=AI+OR+LLM+OR+GPT&points=30",
    "Hugging Face": "https://huggingface.co/blog/feed.xml",
    "TechCrunch IA": "https://techcrunch.com/category/artificial-intelligence/feed/",
    "The Verge IA": "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml",
    "Google AI": "https://blog.google/technology/ai/rss/",
    "OpenAI": "https://openai.com/news/rss.xml",
    "GitHub Blog IA": "https://github.blog/ai-and-ml/feed/",
    "MarkTechPost": "https://www.marktechpost.com/feed/",
}

HORAS_ATRAS = 48          # las herramientas nuevas salen menos seguido que las noticias
MAX_CANDIDATAS = 60
CUANTAS = 3               # cuantas herramientas / tips por dia
MODELO = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
MODELOS_RESPALDO = ["gemini-3.6-flash"]
ESPERAS_REINTENTO = [20, 60, 120]
USER_AGENT = "Mozilla/5.0 (compatible; HerramientasIA/1.0)"


# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------

def enviar_telegram(texto: str) -> None:
    token = os.environ["TELEGRAM_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(
        url,
        json={
            "chat_id": chat_id,
            "text": texto[:4000],
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=30,
    )
    if not resp.ok:
        raise RuntimeError(f"Telegram respondio {resp.status_code}: {resp.text}")


# ---------------------------------------------------------------------------
# Recoleccion y limpieza
# ---------------------------------------------------------------------------

def limpiar_html(texto: str) -> str:
    texto = re.sub(r"<[^>]+>", " ", texto or "")
    texto = html.unescape(texto)
    return re.sub(r"\s+", " ", texto).strip()


def normalizar_titulo(titulo: str) -> str:
    return re.sub(r"[^a-z0-9]", "", titulo.lower())


def recolectar() -> list[dict]:
    limite = datetime.now(timezone.utc) - timedelta(hours=HORAS_ATRAS)
    noticias = []

    for fuente, url in FEEDS.items():
        try:
            feed = feedparser.parse(url, agent=USER_AGENT)
        except Exception as e:  # noqa: BLE001
            print(f"[aviso] {fuente}: error al leer el feed ({e})")
            continue

        if not feed.entries:
            print(f"[aviso] {fuente}: sin entradas (feed caido o direccion cambiada)")
            continue

        encontradas = 0
        for e in feed.entries:
            t = e.get("published_parsed") or e.get("updated_parsed")
            if not t:
                continue
            fecha = datetime.fromtimestamp(calendar.timegm(t), tz=timezone.utc)
            if fecha < limite:
                continue
            titulo = limpiar_html(e.get("title", ""))
            enlace = e.get("link", "")
            if not titulo or not enlace:
                continue
            noticias.append(
                {
                    "fuente": fuente,
                    "titulo": titulo,
                    "enlace": enlace,
                    "resumen": limpiar_html(e.get("summary", ""))[:400],
                    "fecha": fecha,
                }
            )
            encontradas += 1
        print(f"[ok] {fuente}: {encontradas} entradas recientes")

    vistos_enlace, vistos_titulo, unicas = set(), set(), []
    for n in sorted(noticias, key=lambda x: x["fecha"], reverse=True):
        clave_t = normalizar_titulo(n["titulo"])
        if n["enlace"] in vistos_enlace or clave_t in vistos_titulo:
            continue
        vistos_enlace.add(n["enlace"])
        vistos_titulo.add(clave_t)
        unicas.append(n)

    return unicas[:MAX_CANDIDATAS]


# ---------------------------------------------------------------------------
# Seleccion con Gemini
# ---------------------------------------------------------------------------

def _llamar_gemini(prompt: str) -> str:
    from google import genai
    from google.genai import types

    cliente = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.3,
    )

    modelos = [MODELO] + [m for m in MODELOS_RESPALDO if m != MODELO]
    ultimo_error = None
    for modelo in modelos:
        for intento, espera in enumerate(ESPERAS_REINTENTO + [None], 1):
            try:
                respuesta = cliente.models.generate_content(
                    model=modelo, contents=prompt, config=config
                )
                print(f"[ok] Gemini respondio con {modelo} (intento {intento})")
                return respuesta.text
            except Exception as e:  # noqa: BLE001
                codigo = getattr(e, "code", None) or getattr(e, "status_code", None)
                ultimo_error = e
                temporal = codigo in (429, 500, 502, 503, 504)
                print(f"[aviso] {modelo}, intento {intento}: {type(e).__name__} {codigo}")
                if codigo == 404:
                    break
                if not temporal:
                    raise
                if espera is None:
                    break
                time.sleep(espera)
    raise RuntimeError(f"Gemini no respondio con ningun modelo: {ultimo_error}")


def elegir_con_gemini(candidatas: list[dict]) -> list[dict]:
    lista = "\n".join(
        f"[{i}] ({n['fuente']}) {n['titulo']} -- {n['resumen']}"
        for i, n in enumerate(candidatas)
    )

    prompt = f"""Eres un curador de herramientas de inteligencia artificial para una persona que quiere
estar al dia con lo que sale al mercado y aprender a usarlo en su trabajo.
De la lista siguiente (ultimas 48 horas), elige las {CUANTAS} entradas MAS UTILES Y PRACTICAS.

Prioriza, en orden:
1. Herramientas, apps o funciones NUEVAS de IA que alguien pueda empezar a usar ya.
2. Actualizaciones importantes de herramientas conocidas (ChatGPT, Claude, Gemini, Copilot, etc.).
3. Nuevos usos practicos o flujos de trabajo que ahora son posibles gracias a la IA.
Descarta: noticias corporativas o de inversion, regulacion, investigacion puramente academica,
rumores y publicidad. Si una entrada no es una herramienta, funcion o uso practico, no la elijas
salvo que no haya mas opciones. Busca variedad: no repitas la misma herramienta ni el mismo tipo de uso.

Para cada una devuelve:
- "indice": el numero entre corchetes de la lista.
- "herramienta": nombre de la herramienta o funcion.
- "novedad": 1 o 2 lineas en espanol: que salio o que cambio.
- "sirve_para": 1 linea en espanol: para que sirve, en palabras simples.
- "tip": 1 o 2 lineas en espanol con una forma concreta de empezar a usarla o un ejemplo de uso.
Basate SOLO en la informacion de la lista; no inventes funciones, precios ni cifras.
Si la lista no da suficiente informacion para el tip, escribe un tip prudente y general
(por ejemplo, "Entra al enlace y prueba la version gratuita con una tarea sencilla") sin inventar detalles.

Responde unicamente con un arreglo JSON de {CUANTAS} objetos.

ENTRADAS:
{lista}
"""

    elegidas = json.loads(_llamar_gemini(prompt))
    resultado = []
    for item in elegidas[:CUANTAS]:
        try:
            i = int(item["indice"])
        except (KeyError, ValueError, TypeError):
            continue
        if not 0 <= i < len(candidatas):
            continue  # indice invalido: se descarta en vez de inventar
        base = candidatas[i]
        resultado.append(
            {
                "herramienta": item.get("herramienta") or base["titulo"],
                "novedad": item.get("novedad", ""),
                "sirve_para": item.get("sirve_para", ""),
                "tip": item.get("tip", ""),
                "enlace": base["enlace"],  # el enlace sale de nuestros datos, no de Gemini
                "fuente": base["fuente"],
            }
        )
    return resultado


# ---------------------------------------------------------------------------
# Mensaje
# ---------------------------------------------------------------------------

def _e(texto: str) -> str:
    return html.escape(texto, quote=False)


def armar_mensaje(items: list[dict], plan_b: bool = False) -> str:
    hoy = datetime.now().strftime("%d/%m/%Y")
    partes = [f"<b>Herramientas y tips de IA de hoy</b> ({hoy})\n"]
    for n, item in enumerate(items, 1):
        bloque = f"<b>{n}. {_e(item['herramienta'])}</b>\n"
        if item.get("novedad"):
            bloque += f"<b>Que hay de nuevo:</b> {_e(item['novedad'])}\n"
        if item.get("sirve_para"):
            bloque += f"<b>Sirve para:</b> {_e(item['sirve_para'])}\n"
        if item.get("tip"):
            bloque += f"<b>Tip:</b> {_e(item['tip'])}\n"
        bloque += (
            f"<a href=\"{html.escape(item['enlace'], quote=True)}\">"
            f"Probar / leer en {_e(item['fuente'])}</a>\n"
        )
        partes.append(bloque)
    if plan_b:
        partes.append("<i>Nota: hoy Gemini no estuvo disponible; estas son las entradas mas recientes, sin seleccion ni tip por IA.</i>")
    return "\n".join(partes)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------

def main() -> None:
    args = set(sys.argv[1:])

    if "--hola" in args:
        enviar_telegram("Hola. Si lees esto, el bot de herramientas de IA funciona.")
        print("Mensaje de prueba enviado.")
        return

    candidatas = recolectar()
    print(f"\nCandidatas tras limpiar duplicados: {len(candidatas)}")

    if not candidatas:
        mensaje = "Hoy no encontre herramientas nuevas en las fuentes configuradas."
    else:
        try:
            items = elegir_con_gemini(candidatas)
        except Exception as e:  # noqa: BLE001
            # Plan B: Gemini no respondio. Se envian las entradas mas recientes tal cual.
            print(f"[aviso] Gemini fallo ({type(e).__name__}); se envia version sin IA")
            items = [
                {
                    "herramienta": n["titulo"],
                    "novedad": n["resumen"][:200],
                    "sirve_para": "",
                    "tip": "",
                    "enlace": n["enlace"],
                    "fuente": n["fuente"],
                }
                for n in candidatas[:CUANTAS]
            ]
            mensaje = armar_mensaje(items, plan_b=True)
        else:
            mensaje = armar_mensaje(items) if items else "Gemini no devolvio herramientas validas hoy."

    if "--seco" in args:
        print("\n--- VISTA PREVIA (no se envia) ---\n")
        print(mensaje)
        return

    enviar_telegram(mensaje)
    print("Reporte enviado a Telegram.")


if __name__ == "__main__":
    main()
