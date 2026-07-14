
def run_chatbot():

    print("I can chat, answer questions, or tell you about myself.")
    print("To leave the chat, type 'exit', 'quit', or 'bye'.\n")

    # 2. Run continuously using a while loop until the user exits
    while True:
        # 3. Accept user input using input()
        # 4. Convert user input to lowercase using .lower() and strip whitespace using .strip()
        user_input = input("You: ").strip().lower()

        # 5. Check for exit commands first (bye, exit, quit)
        if user_input == "exit" or user_input == "quit" or user_input == "bye":
            # Print a goodbye message before exiting
            print("Chatbot: Goodbye! Have a wonderful day!")
            break

        # 6. Handle multiple greetings
        elif user_input == "hi" or user_input == "hello" or user_input == "hey" or user_input == "good morning" or user_input == "good evening":
            print("Chatbot: Hello! Hope you are having a great day. How can I help you today?")

        # 7. Handle common conversation questions
        elif user_input == "how are you":
            print("Chatbot: I'm just a Python program, but I'm doing great! How are you doing?")

        elif user_input == "what is your name":
            print("Chatbot: I am SimpleBot, your friendly rule-based AI companion.")

        elif user_input == "who made you":
            print("Chatbot: I was created by an aspiring Python developer under the guidance of an AI mentor!")

        elif user_input == "what can you do":
            print("Chatbot: I can answer basic questions, greet you, and demonstrate how rule-based systems work.")

        elif user_input == "thank you":
            print("Chatbot: You're welcome! I'm always happy to help.")

        # 8. If the user enters an unknown question, display the fallback message
        else:
            print("Chatbot: Sorry, I don't understand that. Please try something else.")

# The entry point of the script: run the chatbot if this file is executed directly
if __name__ == "__main__":
    run_chatbot()
