from langchain_text_splitters import RecursiveCharacterTextSplitter,Language


text=""""MS Dhoni, widely regarded as one of the greatest captains in the history of cricket, is celebrated for his calm personality, sharp cricketing mind, and extraordinary finishing ability. Born on July 7, 1981, in Ranchi, Jharkhand, Dhoni began his journey as a wicketkeeper-batsman and quickly rose to international fame with his aggressive batting style and fearless attitude. He made his debut for the Indian cricket team in 2004 and soon became a key player due to his explosive performances.
"""


splitter = RecursiveCharacterTextSplitter(
    chunk_size=125,
    chunk_overlap =0,
    
)

result = splitter.split_text(text)
print(result)

