# Hudobniny | RAG Studio 2.0

Projekt MAOP – inteligentný asistent pre e-shop s hudobninami.

## Spustenie na Windows (PowerShell)

1. Rozbaľ ZIP. Otvor priečinok `hudobniny_rag` vo VS Code. Ak máš PDF v starom projekte, skopíruj ich do `data/pdf` alebo ich nahraj cez aplikáciu. ZIP neobsahuje stiahnuté manuály; odkazy sú v SOURCES.md.
2. V termináli v tomto priečinku vykonaj:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull bge-m3
Copy-Item .env.example .env
```

3. Otvor `.env` a za `GEMINI_API_KEY=` vlož svoj nový platný kľúč. Nepridávaj ho do odovzdávaného ZIP ani Git repozitára. Ak nechceš ukladať kľúč do súboru, nastav ho v PowerShelli alebo ho zadaj do poľa v aplikácii. Pôvodný zverejnený kľúč zruš.
4. Spusti aplikáciu:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Otvoriť http://localhost:8501. Ollama musí bežať na localhost:11434. Over `ollama list`. Lokálny jazykový model nie je nutný pre Gemini; pre lokálne generovanie môžeš použiť existujúci chat model alebo `ollama pull qwen3:4b`.

## Použitie

- V bočnom paneli je predvolený Gemini API model `gemini-3.5-flash-lite`, ktorý používateľ úspešne otestoval samostatne. Model možno zmeniť. Pri chybe 503 zvoľ iný dostupný model alebo lokálnu Ollamu; prepnutie je manuálne.
- Na karte Dokumenty nahraj PDF, klikni na uloženie a vytvorenie indexu. Indexovanie sa spustí aj pri prvej otázke. Cache `.cache` je rozdelená po súboroch a zohľadňuje obsah súboru a embedding model. Prvé indexovanie môže trvať dlhšie.
- Na karte Asistent zvoľ OWL + PDF, Iba OWL, Iba PDF alebo Bez RAG. Porovnanie vykoná až štyri generovania nad tou istou otázkou. Výsledky, časy a získané úryvky sa zobrazia pod odpoveďou.
- Ontológia zobrazuje štatistiky, katalóg cez SPARQL a okolie vybranej inštancie v grafe. História ukladá samostatné otázky, odpovede a zdroje lokálne do JSON; možno ju exportovať a vymazať.

## Dokumentácia – návrh na obhajobu

Cieľ: využiť doménovú OWL ontológiu a odborné manuály pri odpovediach na otázky o hudobninách. Hybridná architektúra: lokálny retrieval cez Ollamu a BGE-M3, generovanie cez Gemini API alebo lokálneho poskytovateľa Ollama.

Ontológia: 91 pomenovaných tried, 27 objektových vlastností, 21 dátových vlastností, 54 pomenovaných inštancií, 972 RDF trojíc. Priamy SPARQL dotaz vráti 18 modelových produktov. Zachovaný namespace a pôvodný rozšírený OWL súbor. Ceny a zásoby sú ilustračné.

Pipeline: RDFLib načíta OWL a vytvorí textové reprezentácie 145 tried/inštancií vrátane vzťahov. PyPDF extrahuje text po stranách; chunky do 180 slov s prekrytím 30 slov. Ollama `/api/embed` vytvorí normalizované vektory, NumPy vypočíta kosínusovú podobnosť. Z každého typu zdroja sa vyberie top-k. Režimy s OWL navyše dostávajú deterministický SPARQL katalóg. Kontext sa označí identifikátormi S1, S2 atď. a vloží do promptu. Gemini cez google-genai alebo Ollama `/api/chat` generuje odpoveď. Aplikácia zobrazuje presné získané úryvky a kontroluje existenciu identifikátorov citácií, nie správnosť tvrdení.

Obmedzenia: PDF sa spracúvajú textovo, bez OCR, obrázkov a zvuku. Nejde o plnohodnotnú obrazovo-zvukovú multimodalitu. Aplikácia nepoužíva OWL reasoner, iba explicitné RDF dáta a SPARQL hierarchiu. Ontológiu možno kontrolovať v Protégé cez HermiT. Otázky sú nezávislé, nejde o viacťahovú konverzáciu. Pri Gemini sa otázka a vybraný kontext odosielajú Googlu. Neposielaj súkromné údaje. Kvalita a rýchlosť závisia od modelov a dokumentov. Nahratie a uloženie PDF nie je overením jeho odborného obsahu. Čas indexovania nie je súčasťou meraného času odpovede. Automatický fallback nie je implementovaný; poskytovateľa možno prepnúť manuálne.

## Testovací plán

| Otázka | Očakávanie |
|---|---|
| Koľko stojí Yamaha C40? | Modelová cena z OWL |
| Aké príslušenstvo je kompatibilné s Yamaha C40? | Vzťahy z OWL |
| Koľko klávesov má Roland FP-30X? | 88 podľa OWL |
| Ktoré produkty nie sú skladom? | SPARQL katalóg |
| Ako sa používa Roland FP-30X? | Konkrétne strany PDF po pridaní manuálu |
| Odporuč gitaru do 100 € a vysvetli starostlivosť o ňu. | OWL + PDF |
| Akú farbu má Demo cajon? | Chýbajúci údaj, bez vymýšľania |

Porovnaj odpovede štyroch režimov pri rovnakom LLM, zhodnoť vecnú správnosť, zdroje a časy. Skutočné výsledky zaznamenaj až po spustení na vlastnom PC. História umožňuje export experimentov.

Automatické testy backendu: `python -m unittest -v test_core`. Päť testov kontroluje skutočnú ontológiu, SPARQL, izoláciu režimov, retrieval s umelými vektormi, cache a prázdny PDF. Celá aplikácia nebola v tomto prostredí spustená s reálnym Gemini/Ollama, Streamlit nebol dostupný. Testy nenahrádzajú integráciu na počítači používateľa.

## Obhajoba (5–7 min)

1. Ukáž pôvodný problém a rozšírenú ontológiu v Protégé.
2. Vysvetli RDF trojice, SPARQL, chunky, embeddingy a kosínusovú podobnosť.
3. Predveď správu PDF a graf inštancie.
4. Polož rovnakú otázku v štyroch režimoch; porovnaj výsledky.
5. Ukáž zdroje a negatívny test, vysvetli cloudové generovanie a obmedzenia. RAG nie je trénovanie LLM.
