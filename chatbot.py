# import random
# import nltk
# from nltk.corpus import words

# # Download the word corpus if not already downloaded
# nltk.download('words')

# class ChatBot:
#     def __init__(self):
#         self.word_list = set(words.words())  # Load English words dictionary

#     def get_suggestion(self, word):
#         word = word.lower()
#         possible_words = [w for w in self.word_list if w.startswith(word)]
        
#         if possible_words:
#             return random.choice(possible_words)  # Pick a random valid word
#         return "No suggestions found. Keep signing!"  # Fallback message




import random
import nltk
from nltk.corpus import words

# Download the word corpus if not already downloaded
nltk.download('words')

class ChatBot:
    def __init__(self):
        self.word_list = sorted(set(words.words()))  # Load English words in sorted order

    def get_suggestion(self, word, page=0):
        word = word.lower()
        possible_words = [w for w in self.word_list if w.startswith(word)]
        
        # Pagination: Show only 10 words at a time
        start_idx = page * 10
        end_idx = start_idx + 10
        suggestions = possible_words[start_idx:end_idx]

        if suggestions:
            return suggestions  # Return a list of 10 words
        return ["No more suggestions available."]  # Fallback message
