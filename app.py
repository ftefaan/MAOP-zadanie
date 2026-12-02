import os, json, re, time, hashlib
from pathlib import Path
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from core import *

load_dotenv(ROOT/'.env')
PDF_DIR.mkdir(parents=True,exist_ok=True)
HISTORY=ROOT/'chat_history.json'
st.set_page_config(page_title='Hudobniny | RAG Studio',page_icon='🎵',layout='wide')
st.title('🎵 Hudobniny | RAG Studio')
st.caption('Doménová ontológia · Lokálne embeddingy Ollama · Gemini Cloud alebo lokálny LLM')

@st.cache_data(show_spinner=False)
def read_models():
    try: return local_models(),None
    except Exception as e: return [],str(e)

@st.cache_resource(show_spinner=False)
def read_graph(signature): return Graph().parse(OWL_PATH)

@st.cache_data(show_spinner=False)
def pdf_inventory(signature):
    return [(p.name,round(p.stat().st_size/1024,1)) for p in sorted(PDF_DIR.glob('*.pdf'))]

def file_signature(): return tuple((p.name,p.stat().st_mtime_ns,p.stat().st_size) for p in sorted(PDF_DIR.glob('*.pdf')))

def load_history():
    try: return json.loads(HISTORY.read_text(encoding='utf-8'))
    except (OSError,ValueError): return []

def persist_history():
    HISTORY.write_text(json.dumps(st.session_state.history,ensure_ascii=False,indent=2),encoding='utf-8')

if 'history' not in st.session_state: st.session_state.history=load_history()
if 'index_data' not in st.session_state: st.session_state.index_data=None
if 'results' not in st.session_state: st.session_state.results=[]

with st.sidebar:
    st.header('Nastavenia')
    if st.button('Obnoviť zoznam Ollama modelov'):
        read_models.clear(); st.rerun()
    models,model_error=read_models()
    names=[m['name'] for m in models]
    if model_error: st.warning('Ollama nie je dostupná na localhost:11434.')
    else: st.success(f'Ollama dostupná · {len(names)} modelov')
    provider=st.radio('Generovanie odpovedí',['Gemini API','Ollama (lokálne)'])
    key=os.getenv('GEMINI_API_KEY','')
    if provider=='Gemini API':
        model=st.text_input('Gemini model',DEFAULT_GEMINI)
        if not key: key=st.text_input('Gemini API kľúč',type='password',help='Kľúč sa neukladá do histórie.')
        st.caption('Otázka a vybrané úryvky sa odosielajú Googlu.')
        if key: st.success('API kľúč je nastavený (platnosť overí požiadavka).')
    else:
        chat_names=[n for n in names if not any(x in n.lower() for x in ['embed','bge-m3','minilm'])]
        model=st.selectbox('Ollama model',chat_names) if chat_names else st.text_input('Ollama model','qwen3:4b')
    embedding=st.text_input('Embedding model','bge-m3')
    digest=next((m.get('digest','') for m in models if m['name'] in (embedding,embedding+':latest')), '')
    k=st.slider('Počet úryvkov na typ zdroja',1,10,4)
    mode=st.radio('Režim znalostí',MODES)
    compare=st.checkbox('Porovnať všetky 4 režimy')
    st.caption('Pri porovnaní sa vykonajú až 4 požiadavky na jazykový model.')
    st.divider()
    st.caption('Ceny a zásoby sú školské modelové údaje. PDF sa spracúvajú textovo, bez OCR.')

try:
    g=read_graph(fingerprint(OWL_PATH)); products=catalog(g)
except Exception as e:
    st.error(f'Ontológiu sa nepodarilo načítať: {e}'); st.stop()

tabs=st.tabs(['💬 Asistent','📚 Dokumenty a index','🕸️ Ontológia','🕓 História'])
with tabs[1]:
    st.subheader('Správa PDF dokumentov')
    uploads=st.file_uploader('Pridať PDF manuály',type=['pdf'],accept_multiple_files=True)
    if st.button('Uložiť vybrané PDF',disabled=not uploads):
        for upload in uploads:
            name=Path(upload.name.replace('\\','/')).name
            data=upload.getvalue()
            if not name.lower().endswith('.pdf') or b'%PDF-' not in data[:1024]:
                st.error(f'{name}: neplatný PDF súbor'); continue
            path=PDF_DIR/name
            if path.exists():
                if path.read_bytes()==data: st.info(f'{name}: už existuje.'); continue
                st.warning(f'{name}: súbor s týmto názvom už existuje. Premenuj nový súbor.'); continue
            path.write_bytes(data); st.success(f'Uložené: {name}')
        st.session_state.index_data=None
    files=pdf_inventory(file_signature())
    st.metric('PDF dokumenty',len(files))
    if files:
        st.dataframe([{'Súbor':name,'Veľkosť KB':size} for name,size in files],hide_index=True,use_container_width=True)
        delete=st.multiselect('Vyber dokumenty na odstránenie',[name for name,_ in files])
        confirm=st.checkbox('Potvrdzujem odstránenie vybraných PDF')
        if st.button('Odstrániť PDF',disabled=not delete or not confirm):
            for name in delete: (PDF_DIR/name).unlink(missing_ok=True)
            # Clear on-disk vectors too, including old versions of deleted files.
            for p in CACHE.glob('*.npz'): p.unlink()
            st.session_state.index_data=None; st.rerun()
    else: st.info('Vlož PDF cez upload alebo priamo do data/pdf.')
    st.subheader('Vektorový index')
    st.write('Embeddingy sú lokálne a ukladajú sa do .cache. Pri ďalšom spustení sa znovu použijú nezmenené dokumenty.')
    if st.button('Vymazať cache embeddingov'):
        for p in CACHE.glob('*.npz'): p.unlink()
        st.session_state.index_data=None; st.success('Cache vymazaná.')

# Content and model signature prevents stale index use after document changes.
sig=(fingerprint(OWL_PATH),file_signature(),embedding,digest)
def ensure_index():
    previous=st.session_state.index_data
    if previous and previous['sig']==sig: return previous
    sources=[]; rows=[]; warnings=[]
    inputs=[(OWL_PATH,lambda:(ontology_docs(g),0))]+[(p,lambda p=p:pdf_docs(p)) for p in sorted(PDF_DIR.glob('*.pdf'))]
    bar=st.progress(0,text='Pripravujem index…')
    for i,(path,fn) in enumerate(inputs):
        try:
            docs,vec,empty,hit=cached_source(path,fn,embedding,digest,lambda a,b:bar.progress((i+a/b)/len(inputs),text=f'{path.name}: {a}/{b} úryvkov'))
        except Exception as e:
            if path==OWL_PATH: bar.empty(); raise
            warnings.append(f'{path.name}: {e}'); bar.progress((i+1)/len(inputs)); continue
        sources.append((docs,vec)); rows.append({'Zdroj':path.name,'Úryvky':len(docs),'Strany bez textu':empty,'Cache':'Áno' if hit else 'Nie'})
        if empty: warnings.append(f'{path.name}: {empty} strán bez extrahovateľného textu.')
        bar.progress((i+1)/len(inputs),text=path.name)
    bar.empty()
    result={'sig':sig,'sources':sources,'rows':rows,'warnings':warnings}
    # Do not keep incomplete index in memory if a source failed; allow a retry.
    if len(rows)==len(inputs): st.session_state.index_data=result
    return result

with tabs[1]:
    if st.button('Vytvoriť / načítať index',type='primary'):
        try:
            idx=ensure_index()
            st.success('Index pripravený.')
            for w in idx['warnings']: st.warning(w)
            st.dataframe(idx['rows'],hide_index=True)
        except Exception as e: st.error(f'Indexovanie zlyhalo: {e}. Skontroluj Ollamu a embedding model.')
    idx=st.session_state.index_data
    if idx and idx['sig']==sig:
        st.metric('Indexované úryvky',sum(r['Úryvky'] for r in idx['rows']))
        st.dataframe(idx['rows'],hide_index=True,use_container_width=True)
        for w in idx['warnings']: st.warning(w)
    else: st.caption('Index ešte nie je načítaný pre aktuálne dokumenty a model. Vytvorí sa aj automaticky pri otázke.')

with tabs[2]:
    st.subheader('OWL znalostný graf')
    metrics=st.columns(5)
    for c,(name,value) in zip(metrics,stats(g).items()): c.metric(name,value)
    st.subheader('Produktový katalóg (SPARQL)')
    st.dataframe(products,hide_index=True,use_container_width=True)
    st.caption('Priamy SPARQL dotaz; nejde o text vygenerovaný LLM.')
    entities=sorted(set(g.subjects(RDF.type,OWL.NamedIndividual)),key=lambda x:label(g,x))
    entity=st.selectbox('Vyber inštanciu na vizualizáciu',entities,format_func=lambda x:label(g,x))
    if entity is not None:
        st.graphviz_chart(graph_dot(g,entity),use_container_width=True)
        st.dataframe([{'Vlastnosť':label(g,p),'Hodnota':label(g,o) if isinstance(o,URIRef) else str(o)} for p,o in g.predicate_objects(entity)],hide_index=True)
    st.caption('Graf zobrazuje explicitné lokálne vzťahy vybranej inštancie, maximálne 45 hrán; nejde o kompletný OWL reasoner.')

with tabs[0]:
    st.subheader('Polož otázku o hudobninách')
    a,b,c=st.columns(3)
    a.metric('Produkty v katalógu',len({x['Produkt'] for x in products})); b.metric('PDF',len(list(PDF_DIR.glob('*.pdf')))); c.metric('Režim', 'Porovnanie' if compare else mode)
    with st.form('ask'):
        question=st.text_area('Otázka',placeholder='Odporuč gitaru do 100 € a vysvetli starostlivosť o ňu.',height=100)
        submitted=st.form_submit_button('Odpovedať',type='primary')
    if submitted and question.strip():
        st.session_state.results=[]
        modes=MODES if compare else [mode]
        found=[]; retrieval_time=0; retrieval_error=None
        if any(m!='Bez RAG' for m in modes):
            try:
                idx=ensure_index()
                for w in idx['warnings']: st.warning(w)
                start=time.perf_counter(); found=retrieve(question,embedding,idx['sources'],k); retrieval_time=time.perf_counter()-start
            except Exception as e: retrieval_error=str(e); st.error(f'Vyhľadávanie zlyhalo: {e}')
        for m in modes:
            if m!='Bez RAG' and retrieval_error: continue
            prompt,selected=build_prompt(question,m,found,products)
            if m=='Iba PDF' and not selected:
                st.warning('Iba PDF: nie sú dostupné textové úryvky.'); continue
            if m=='OWL + PDF' and not any(s['source'].startswith('PDF:') for s in selected): st.warning('Kombinovaný režim má dostupnú iba ontológiu.')
            start=time.perf_counter()
            try:
                with st.spinner(f'{model} · {m}'): answer=generate(prompt,provider,model,key)
            except Exception as e:
                # Avoid displaying keys in error messages from external SDKs.
                msg=str(e); msg=msg.replace(key,'[API kľúč]') if key else msg
                st.error(f'{m}: {msg}'); continue
            entry={'time':datetime.now().isoformat(timespec='seconds'),'question':question,'mode':m,'provider':provider,'model':model,'answer':answer,'generation_s':round(time.perf_counter()-start,2),'retrieval_s':round(retrieval_time if m!='Bez RAG' else 0,2),'sources':selected}
            st.session_state.results.append(entry); st.session_state.history.append(entry); persist_history()
    for entry in st.session_state.results:
        with st.container(border=True):
            st.markdown(f"**{entry['mode']} · {entry['model']}**")
            st.caption(f"Otázka: {entry['question']}")
            st.caption(f"Generovanie: {entry['generation_s']:.2f} s · Vyhľadanie: {entry['retrieval_s']:.2f} s (bez indexovania)")
            st.markdown(entry['answer'])
            if entry['sources']:
                ids=set(re.findall(r'\[(S\d+)\]',entry['answer'])); valid={s['id'] for s in entry['sources']}
                if not ids: st.warning('Model neuviedol citácie vo formáte [S1].')
                elif ids-valid: st.warning('Model uviedol neznáme identifikátory citácií.')
                with st.expander('Vyhľadané zdroje a úryvky'):
                    for s in entry['sources']:
                        score='' if s['score'] is None else f" · podobnosť {s['score']:.3f}"
                        st.markdown(f"**[{s['id']}] {s['source']}**{score}"); st.write(s['text'])
    if len(st.session_state.results)>1:
        st.dataframe([{'Režim':r['mode'],'Generovanie (s)':r['generation_s'],'Získané zdroje':len(r['sources'])} for r in st.session_state.results],hide_index=True)

with tabs[3]:
    st.subheader('História otázok a experimentov')
    st.caption('Ukladá sa lokálne do chat_history.json; otázky sa hodnotia samostatne, nejde o viacťahovú konverzáciu.')
    history=st.session_state.history
    st.download_button('Export histórie JSON',json.dumps(history,ensure_ascii=False,indent=2),file_name='chat_history.json',mime='application/json')
    if st.button('Vymazať históriu'):
        st.session_state.history=[]; st.session_state.results=[]; persist_history(); st.rerun()
    for r in reversed(history):
        with st.expander(f"{r['time']} · {r['mode']} · {r['question'][:80]}"):
            st.caption(f"{r['provider']} / {r['model']} · {r['generation_s']} s")
            st.markdown(r['answer'])
