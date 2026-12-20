"""Render the report for the supplied seed-42 snapshot. Run from project root."""
import os
author=os.getenv("REPORT_AUTHOR","OralGuard")
student_id=os.getenv("REPORT_ID","")
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
for alias,font in [('Serif','instrumentserif'),('Sans','dmsans')]:
    fm.registerFont(TTFont(alias,'fonts/'+font+'.ttf'))
pdf=Canvas('report/OralGuard.pdf',pagesize=(960,540))
pdf.setTitle('OralGuard | Written answer classification')
pdf.setAuthor(author)
ink,clay,gold,bone,muted='#211711','#bd4d2b','#e3a43e','#f6f1e8','#6f6257'
def text(x,y,s,size=18,color=ink,font='Sans'):
    pdf.setFillColor(HexColor(color))
    pdf.setFont(font,size)
    assert x+fm.stringWidth(s,font,size)<945,s
    pdf.drawString(x,540-y,s)
def bg(c):
    pdf.setFillColor(HexColor(c))
    pdf.rect(0,0,960,540,stroke=0,fill=1)
def paragraph(x,y,s,w,size=18,color=ink):
    for line in simpleSplit(s,'Sans',size,w):
        text(x,y,line,size,color)
        y+=size*1.37
    return y
def page(n,section,title,body,side,caption='',chart=False,code=False):
    bg(bone)
    text(49,44,'ORALGUARD     /     '+section.upper(),13,clay)
    text(855,44,f'{n:02} / 15',14,muted)
    text(48,115,title,48,ink,'Serif')
    y=178
    for block in body.split('|'):
        y=paragraph(50,y,block,368 if chart else 395,18)+16
    assert y<506,(n,y)
    if chart:
        pdf.drawImage('results/'+side+'.png',435,83,width=480,height=307,preserveAspectRatio=True)
    elif code:
        for i,line in enumerate(side.split('|')):
            text(473,200+i*29,line,14,clay,'Courier')
    else:
        y=196
        for pair in side.split('|'):
            value,detail=pair.split('~')
            text(493,y,value,34,clay,'Serif')
            y=paragraph(494,y+29,detail,405,16,muted)+37
        assert y<532,(n,y)
    text(50,508,caption,14,muted)
    pdf.showPage()
bg('#17120f')
text(53,58,'NEURAL NETWORKS     /     RESEARCH PROJECT',15,gold)
text(48,228,'OralGuard',126,bone,'Serif')
text(55,287,'Can a neural network distinguish human and ChatGPT answers?',25,bone)
text(55,328,'A written benchmark for a proposed oral exam study',20,gold)
text(55,449,author,25,bone)
text(55,486,'University ID  '+student_id if student_id else '',17,bone)
pdf.showPage()
page(1,'Abstract','What changed when we added writing style?',
'We tested whether an answer’s opening and writing style help a neural network identify its source. Each test question had one human answer and one ChatGPT answer.|The enhanced network made 26 fewer errors than the word-only model. Logistic regression made two fewer errors than the enhanced network.',
'96.26%~Word-only neural network|97.97%~Neural network with writing style features|98.10%~Logistic regression with the same features',
'These results apply to 1,524 written answers from HC3. We collected no oral responses.')
page(2,'Introduction and objectives','What can an answer tell us about its source?',
'In an oral exam, a student might read a generated response, paraphrase it or answer independently. Those conditions require recordings and consent to study.|Our first experiment asks a narrower question. Can a classifier identify who wrote an English answer to a question it has never seen?',
'Class 0~A human wrote the answer in HC3.|Class 1~ChatGPT generated the answer in HC3.|Research objective~Compare the neural network with two traditional classifiers on identical questions.',
'Writing style alone cannot establish what a student did during an exam.')
page(3,'Dataset','Each question contributes two answers',
'We chose the first valid human and ChatGPT answer for each question in two English HC3 files. After cleaning, 3,911 finance pairs and 1,169 open-domain pairs remained.|This gives each class 5,080 answers. Finance accounts for 77% of the questions, so its writing conventions influence the overall score.',
'class_distribution','Source: Guo et al. (2023), HC3. The dataset archive includes source links and licensing details.',True)
page(4,'Preprocessing','How we kept questions out of training',
'We normalized Unicode and whitespace while retaining punctuation. We skipped incomplete pairs, duplicate questions and pairs containing repeated answers.|We assigned whole questions to one partition using seed 42. We learned vocabularies and scaling factors from training answers only.',
'7,112 training answers~The models learned from 3,556 questions.|1,524 validation answers~We used 762 questions to select the epoch.|1,524 test answers~We reserved 762 other questions for evaluation.',
'The classifier sees only answer text. It never receives the question, domain or original row number.')
page(5,'Opening phrases','Both classes use the same openings',
'The model learns prefixes of one to five words. It retains up to 750 that appear in at least two training answers.|A phrase may be common in one class and still occur in the other. The network also considers the rest of the response, including how often sentences begin with the same word.',
'“There are several”~226 ChatGPT answers and 6 human answers|“If you are”~64 ChatGPT answers and 14 human answers|“It is generally”~107 ChatGPT answers and 0 human answers',
'Counts use the model’s first three tokens for each training answer, ignoring case and punctuation.')
page(6,'Feature extraction','How text becomes 9,767 numbers',
'TF-IDF gives more weight to terms that recur in an answer but appear in fewer training documents. Each text feature block uses its own vocabulary and length normalization.|For a term appearing c times, the term weight is 1 + ln(c). Its inverse document frequency uses N training answers and document count df.',
'5,000 words~IDF = 1 + ln((1 + N) / (1 + df))|4,000 fragments and 750 prefixes~Character fragments span three to five characters.|17 style measurements~We standardize length, punctuation, word variety and related signals, then multiply by 0.12.',
'The enhanced model tests these additions together. We cannot attribute the entire gain to opening words.')
page(7,'ANN architecture','How the network scores an answer',
'Each neuron multiplies inputs by learned weights and adds a bias. ReLU keeps positive values and sets negative values to zero.|During training, dropout randomly removes 30% of the first hidden layer’s activations. At inference, both hidden layers use all units.',
'model = keras.Sequential([|    keras.Input((width,)),|    keras.layers.Dense(128, activation="relu"),|    keras.layers.Dropout(0.3),|    keras.layers.Dense(64, activation="relu"),|    keras.layers.Dense(1, activation="sigmoid")|])',
'Source: src/train.py. The fitted feature matrix determines the input width.',code=True)
page(8,'Mathematics','How the network learns from errors',
'Forward propagation transforms the vector through both hidden layers. A sigmoid maps the final weighted sum to a score between zero and one.|Binary cross-entropy penalizes confident mistakes. Backpropagation applies the chain rule to compute a gradient for each parameter. Adam uses those gradients to update the weights.',
'Hidden layer~h = max(0, Wx + b)|Output score~p = 1 / (1 + exp(−z))|Loss for one answer~L = −y ln(p) − (1 − y) ln(1 − p)',
'The classifier assigns class 1 at p ≥ 0.5. This score has no calibration for cheating risk.')
page(9,'Training','Validation loss selected epoch four',
'Adam used a learning rate of 0.001 and batches of 32 answers. We allowed up to 50 epochs.|Validation loss reached its minimum of 0.06287 at epoch four. Five further epochs failed to improve it, so Keras stopped at epoch nine and restored the epoch-four weights.',
'training_loss','The dashed line marks the saved epoch. Source: results/history.csv.',True)
page(10,'Learning curves','Training accuracy reached 100%',
'By epoch seven the network classified every training example correctly. Validation accuracy stayed near 98%.|This gap shows why training accuracy alone can mislead. We selected the model on validation loss and evaluated the restored weights on separate questions.',
'training_accuracy','Validation accuracy at the selected epoch was 98.16%.',True)
page(11,'Model comparison','Logistic regression made the fewest errors',
'The word-only network made 57 errors. The enhanced network made 31, a gain of 1.71 percentage points in accuracy.|Logistic regression made 29 errors. The five-neighbor model used cosine distance and made 143. All three enhanced models used the same inputs and split.',
'model_comparison','A two-answer difference on a single split is too small to establish a consistent winner.',True)
page(12,'Error analysis','The network flagged 12 human answers',
'Of 762 human answers, 750 received the correct label. The other 12 produced a false positive rate of 1.57%.|The model recognized 743 of 762 ChatGPT answers. Precision was 98.41%, recall was 97.51% and F1 was 97.96%.',
'confusion_matrix','Rows show the true source. Columns show the prediction. Class 0 is human and class 1 is ChatGPT.',True)
page(13,'Generalization','Accuracy varied by subject',
'The enhanced network achieved 98.84% accuracy on 1,202 finance answers and 94.72% on 322 open-domain answers.|Its ROC area was 0.9982. This measures how well it ranks the two classes across thresholds. It cannot show how well scores transfer to another generator or to speech.',
'roc_curve','ROC curves use the same held-out questions for every model.',True)
page(14,'Oral study and ethics','What a separate oral study would require',
'Recruit consenting adults for ungraded simulations. Balance independent, directly read and paraphrased answers. Use comparable prompts and recording conditions.|Keep recordings private. Run Whisper locally, review the transcript and keep each speaker and question out of the other partitions.',
'Recognition errors~Transcription can change word choice and punctuation.|Language differences~Check errors across language backgrounds and answer lengths.|Human oversight~Never use a score to accuse, grade or discipline a participant.',
'The supplied oral CSV is an empty template. No speaker or paraphrase results are available.')
page(15,'Conclusion and references','Writing style helped on this written sample',
'The enhanced network correctly classified 1,493 of 1,524 answers. The gain supports testing writing style alongside word counts on this corpus.|We still need separate tests with spoken answers and unfamiliar generators before drawing conclusions about oral exams.',
'Guo et al. (2023)~How Close is ChatGPT to Human Experts? arXiv:2301.07597|Hello-SimpleAI / HC3~huggingface.co/datasets/Hello-SimpleAI/HC3|Project evidence~src/train.py, results/metrics.csv and results/scores.csv',
'Run docker compose up --build demo and open localhost:8501 to compare two answers with the same start.')
pdf.save()
