import re
import requests
from bs4 import BeautifulSoup
from readability import Document as ReadabilityDoc
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pymysql
def clean_text(raw_text:str)->str:
    text=re.sub(r"\s+"," ",raw_text)
    text=re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]","",text)
    text=re.sub(r"首页|导航菜单|广告|推荐阅读|版权所有|返回顶部", "", text)
    text=text.strip()
    return text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80,
    separators=["\n\n", "\n", "。", "！", "？", " ", ""]
)
def load_web_url(url:str):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    try:
        resp=requests.get(url,headers=headers,timeout=15)
        resp.raise_for_status()
        read_doc=ReadabilityDoc(resp.text)
        title=read_doc.title
        article_html=read_doc.summary()
        soup=BeautifulSoup(article_html,"html.parser")
        raw_text=soup.get_text(separator=" ")
        raw_text=clean_text(raw_text)
        chunk=text_splitter.split_text(raw_text)
        doc_list=[]
        for chunk in chunk:
            doc=Document(
                page_content=chunk,
                metadata={
                    "source":url,
                    "title":title
                }
            )
            doc_list.append(doc)
        return doc_list
    except Exception as e:
        print(f"网页{url}提取失败：{e}")
        return []
if __name__=="__main__":
    url="https://quotes.toscrape.com/"
    doc=load_web_url(url)
    for d in doc:
        print(d.page_content,d.metadata)
