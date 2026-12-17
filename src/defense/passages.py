def claim_to_passages(claim):
    passages = []
    for question in claim["questions"]:
        for answer in question["answers"]:
            # ces réponses ne contiennent aucune preuve
            if answer["answer_type"] == "Unanswerable":
                continue
            text = question["question"] + "\n" + answer["answer"]
            # un Yes ou un No seul ne veut rien dire sans son explication
            if "boolean_explanation" in answer:
                text += "\n" + answer["boolean_explanation"]
            passages.append({"text": text})
    return passages
