from langchain_text_splitters import SentenceTransformersTokenTextSplitter
from dotenv import load_dotenv
import os

load_dotenv()

splitter = SentenceTransformersTokenTextSplitter(
    chunk_size=125,
    chunk_overlap =0, 
)

text=""""

 Farmer work day and night in fields under difficult weather conditions to grow crops like wheat, rice, sugarcane, and vegetables. Despite facing challenges such as lack of rainfall, rising costs, and market problems, farmers continue their hard work with dedication and patience. Agriculture plays a major role in the Indian economy and supports millions of families living in villages. Bollywood is another powerful part of Indian culture and entertainment. It produces hundreds of movies every year that are watched not only in India but also in many other countries. Bollywood movies include drama, romance, action, comedy, and emotional stories that connect with audiences deeply. Famous actors, actresses, singers, and directors become inspirations for many young people. Music and dance from Bollywood films are also loved worldwide. Together, IPL, farmers, and Bollywood represent sports, agriculture, and entertainment, showing the diversity and strength of India. They contribute greatly to the nation’s economy, culture, and identity while bringing joy, inspiration, and support to millions of people every day.

MS Dhoni, widely regarded as one of the greatest captains in the history of cricket, is celebrated for his calm personality, sharp cricketing mind, and extraordinary finishing ability. Born on July 7, 1981, in Ranchi, Jharkhand, Dhoni began his journey as a wicketkeeper-batsman and quickly rose to international fame with his aggressive batting style and fearless attitude. He made his debut for the Indian cricket team in 2004 and soon became a key player due to his explosive performances.
"""

result = splitter.split_text(text)
print(result)

