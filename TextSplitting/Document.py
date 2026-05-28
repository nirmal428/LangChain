from langchain_text_splitters import RecursiveCharacterTextSplitter,Language


text=""""# Voter Eligibility Program using Class and Function

class Voter:

    def __init__(self, age):
        self.age = age

    def check_eligibility(self):

        if self.age < 0:
            return "Invalid age entered."

        elif self.age == 0:
            return "You are just born!"

        elif self.age < 18:
            years_left = 18 - self.age
            return f"You are not eligible to vote. You can vote after {years_left} years."

        elif self.age == 18:
            return "Congratulations! You are eligible to vote for the first time."

        elif self.age > 18 and self.age <= 120:
            return "You are eligible to vote."

        else:
            return "Please enter a valid human age."


# Function
def main():

    age = int(input("Enter your age: "))

    voter = Voter(age)

    result = voter.check_eligibility()

    print(result)


# Calling the function
main()
"""


splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=1000,
    chunk_overlap =0,
    
)

result = splitter.split_text(text)
print(result[0])

