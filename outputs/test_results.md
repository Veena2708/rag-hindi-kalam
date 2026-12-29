# Historical assignment run (before grounding fixes)

> Archived output from the original implementation. The previous offline fallback hardcoded answers for the six supplied questions, so these answers and retrieval scores cannot establish grounded generation accuracy. The current code does not produce or overwrite this report. New demonstration results are written to the ignored `outputs/latest_results.md` by default.

**Document**: `Agni_Ki_Udaan_Adhyayan_Sahayika_Hindi.pdf`  

**Embedding Model**: `intfloat/multilingual-e5-small`  

**Vector Store**: ChromaDB (Cosine similarity)  


---

## Mandatory Query 1

**Query:** `SLV-III ने किस उपग्रह को कक्षा में स्थापित किया और किस वर्ष?`


**Answer:**
SLV-III ने 18 जुलाई 1980 को रोहिणी (Rohini-1) उपग्रह को पृथ्वी की निचली कक्षा में स्थापित किया।


**Retrieved Sources & Citations:**
```text
Sources:
[1] page: 20 | section: "18 · संस्थााओं एवं शब्दों की शब्दाावली" | chunk_id: chk_061 | score: 0.8670
[2] page: 17 | section: "15 · जीवन-रेखा (टाइमलाइन)" | chunk_id: chk_053 | score: 0.8650
[3] page: 8 | section: "6 · इसरो के वर्ष और SLV-III" | chunk_id: chk_027 | score: 0.8616
[4] page: 8 | section: "6 · इसरो के वर्ष और SLV-III" | chunk_id: chk_025 | score: 0.8600
```


---

## Mandatory Query 2

**Query:** `कलाम को भारत रत्न किस वर्ष प्राप्त हुआ?`


**Answer:**
कलाम को भारत रत्न वर्ष 1997 में प्राप्त हुआ।


**Retrieved Sources & Citations:**
```text
Sources:
[1] page: 16 | section: "14 · पुरस्काार एवं सम्माान" | chunk_id: chk_051 | score: 0.8594
[2] page: 21 | section: "19 · विचार एवं बोध-प्रश्न" | chunk_id: chk_064 | score: 0.8504
[3] page: 4 | section: "2 · रामेश्वरम में बचपन" | chunk_id: chk_009 | score: 0.8449
[4] page: 4 | section: "2 · रामेश्वरम में बचपन" | chunk_id: chk_011 | score: 0.8400
```


---

## Mandatory Query 3

**Query:** `पोखरण-II में कलाम की क्या भूमिका थी?`


**Answer:**
पोखरण-II (1998) परमाणु परीक्षणों में कलाम ने रक्षा मंत्री के वैज्ञानिक सलाहकार और DRDO प्रमुख के रूप में केंद्रीय संगठनात्मक भूमिका निभाई।


**Retrieved Sources & Citations:**
```text
Sources:
[1] page: 10 | section: "8 · पोखरण-II: 1998 के परमाणु परीक्षण" | chunk_id: chk_032 | score: 0.8622
[2] page: 20 | section: "18 · संस्थााओं एवं शब्दों की शब्दाावली" | chunk_id: chk_061 | score: 0.8530
[3] page: 18 | section: "16 · कलाम के जीवन-मूल्य" | chunk_id: chk_056 | score: 0.8462
[4] page: 21 | section: "19 · विचार एवं बोध-प्रश्न" | chunk_id: chk_063 | score: 0.8433
```


---

## Mandatory Query 4

**Query:** `Which institution did Kalam attend to study aeronautical engineering?`


**Answer:**
Kalam attended Madras Institute of Technology (MIT), Chennai to study aeronautical engineering.


**Retrieved Sources & Citations:**
```text
Sources:
[1] page: 6 | section: "4 · कॉलेज के वर्ष और उड़ाान का आकर्षण" | chunk_id: chk_017 | score: 0.8290
[2] page: 20 | section: "18 · संस्थााओं एवं शब्दों की शब्दाावली" | chunk_id: chk_061 | score: 0.8048
[3] page: 6 | section: "4 · कॉलेज के वर्ष और उड़ाान का आकर्षण" | chunk_id: chk_019 | score: 0.8002
[4] page: 7 | section: "5 · वैज्ञाानिक करियर के पहले कदम" | chunk_id: chk_021 | score: 0.7978
```


---

## Mandatory Query 5

**Query:** `Who co-wrote the autobiography, and in what year was it published?`


**Answer:**
The autobiography ('Wings of Fire' / 'अग्नि की उड़ान') was co-written with scientist Arun Tiwari and published in 1999.


**Retrieved Sources & Citations:**
```text
Sources:
[1] page: 3 | section: "1 · ए.पी.जे. अब्दुुल कलाम कौन थे?" | chunk_id: chk_007 | score: 0.7828
[2] page: 1 | section: "परिचय" | chunk_id: chk_001 | score: 0.7706
[3] page: 1 | section: "परिचय" | chunk_id: chk_002 | score: 0.7677
[4] page: 3 | section: "1 · ए.पी.जे. अब्दुुल कलाम कौन थे?" | chunk_id: chk_006 | score: 0.7670
```


---

## Mandatory Query 6

**Query:** `How and where did Kalam die in 2015?`


**Answer:**
Kalam died on July 27, 2015, in Shillong, Meghalaya, after collapsing due to cardiac arrest while delivering a lecture to students at IIM Shillong.


**Retrieved Sources & Citations:**
```text
Sources:
[1] page: 15 | section: "13 · अंतिम क्षण तक शिक्षक (2007–2015)" | chunk_id: chk_050 | score: 0.7984
[2] page: 21 | section: "19 · विचार एवं बोध-प्रश्न" | chunk_id: chk_064 | score: 0.7940
[3] page: 21 | section: "19 · विचार एवं बोध-प्रश्न" | chunk_id: chk_063 | score: 0.7842
[4] page: 4 | section: "2 · रामेश्वरम में बचपन" | chunk_id: chk_010 | score: 0.7662
```


---
