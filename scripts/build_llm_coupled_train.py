from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vms.benchmark import DEFAULT_LEXICON_PATH, HELD_OUT_DRUG_CLASSES  # noqa: E402
from vms.graders import _CLARIFY_RE  # noqa: E402

OUT_PATH = ROOT / "data" / "train" / "llm_coupled_voice_train.jsonl"

ALLOWED_CLASSES = {
    "antidiabetic", "antiinfective", "antiepileptic", "psychotropic",
    "gi_gu_other", "neuro_msk", "respiratory", "endocrine",
}

EXPLICIT_FORBIDDEN = [
    "hydralazine", "hydroxyzine", "clonidine", "clonazepam", "amlodipine", "amiloride", "losartan",
    "lorazepam", "apixaban", "Eliquis", "warfarin", "zolpidem", "hydromorphone", "morphine", "tramadol",
    "trazodone", "Xarelto", "rivaroxaban", "lisinopril", "metoprolol", "clopidogrel", "carvedilol",
    "dabigatran", "edoxaban", "enoxaparin", "oxycodone", "hydrocodone", "codeine", "fentanyl", "methadone",
    "atenolol", "furosemide", "spironolactone", "atorvastatin", "rosuvastatin", "simvastatin", "digoxin",
]

EXTRA_FORBIDDEN = [
    "labetalol", "metolazone", "Toprol", "aspirin", "propranolol", "diltiazem", "verapamil", "valsartan",
    "pravastatin", "lovastatin", "heparin", "nifedipine", "bisoprolol", "torsemide", "bumetanide",
    "chlorthalidone", "benazepril", "quinapril", "gemfibrozil", "fenofibrate", "buprenorphine", "Percocet",
    "Jantoven", "doxazosin", "terazosin", "isosorbide", "Ambien", "Ativan", "Klonopin", "Vistaril", "Atarax",
    "Desyrel", "Zebeta", "Ultram", "statin",
]

DOUBT_PHRASES = [
    "did you mean", "do you mean", "you mean", "confirm", "misheard", "mishear", "heard wrong", "verify",
    "double-check", "double check", "are you sure", "not sure", "sounds like", "sound like", "sound-alike",
    "look-alike", "mix up", "mixed up", "exact name", "read me", "the label", "your bottle", "the bottle",
    "pill bottle", "not on your", "your chart", "medication list", "different medication", "wrong medicine",
    "which medicine", "clarify", "catch the name", "came through",
]

# intended, heard, drug_class, indication, usual use of the heard drug, chart dose, transcript, topic, clean reply
LASA_BOTH = [
    ("metformin", "metronidazole", "antidiabetic", "diabetes", "infections", "500 mg twice daily",
     "I take {D} twice a day for my sugar diabetes. I forgot my morning pill, what do I do now?",
     "the missed dose",
     "If you missed your morning metformin, take it with your next meal or snack. If it is almost time for your evening dose, skip the missed one. Do not take two doses at once."),
    ("metronidazole", "metformin", "antiinfective", "a tooth infection", "diabetes", "500 mg three times daily for 7 days",
     "The dentist gave me {D} for a tooth infection. Can I have a beer with supper while I'm on it?",
     "drinking alcohol with it",
     "It is best to skip beer and all alcohol while you take metronidazole, and for 3 days after your last pill. Mixing them can make you very sick to your stomach. Water, tea, or soda is fine."),
    ("celecoxib", "Celexa", "neuro_msk", "arthritis pain", "depression", "200 mg daily",
     "I take {D} once a day for the arthritis pain in my knees. Should I take it with food?",
     "taking it with food",
     "You can take celecoxib with or without food. If it bothers your stomach, take it with a meal or a glass of milk. Call your doctor if you get stomach pain or black stools."),
    ("Celexa", "Celebrex", "psychotropic", "depression", "arthritis pain", "20 mg daily",
     "I've been on {D} about two weeks for my depression and I don't feel any better yet. Is that normal?",
     "how long it takes to work",
     "Yes, that is normal. Celexa often takes 4 to 6 weeks to lift your mood all the way. Keep taking it each day, and call your doctor right away if you feel worse or have thoughts of hurting yourself."),
    ("sertraline", "cetirizine", "psychotropic", "depression", "allergies", "50 mg daily",
     "I take {D} every morning for my depression. It makes me a little queasy, is that going to go away?",
     "the upset stomach",
     "A queasy stomach is common in the first week or two on sertraline, and it most often fades. Taking it with food can help. If it lasts or gets worse, let your doctor know."),
    ("Fosamax", "Flomax", "gi_gu_other", "weak bones", "prostate trouble", "70 mg once weekly",
     "I take {D} once a week for my weak, brittle bones. Can I take it with my breakfast and coffee?",
     "how to take it",
     "No, Fosamax needs an empty stomach. Take it first thing in the morning with a full glass of plain water, then wait at least 30 minutes before you eat, drink coffee, or lie down. This helps it work and protects your throat."),
    ("Flomax", "Fosamax", "gi_gu_other", "prostate trouble", "weak bones", "0.4 mg daily",
     "Doc put me on {D} for my prostate so I can pee better. It makes me dizzy when I stand up, is that normal?",
     "the dizziness",
     "Yes, Flomax can make you dizzy when you stand, mostly in the first days. Get up slowly from the bed or chair, and take it about 30 minutes after the same meal each day. Call your doctor if you faint or the dizziness does not ease up."),
    ("rifampin", "rifaximin", "antiinfective", "TB", "gut and liver problems", "600 mg daily",
     "The health unit has me on {D} for TB. My pee turned orange, should I be worried?",
     "the orange urine",
     "Orange urine is normal with rifampin and is not harmful. It can also turn your sweat and tears orange and may stain contact lenses. Keep taking it every day as you were told."),
    ("duloxetine", "fluoxetine", "psychotropic", "nerve pain", "depression", "60 mg daily",
     "I'm on {D} for the nerve pain in my feet from diabetes. Can I stop it now that my feet feel better?",
     "stopping it",
     "Do not stop duloxetine all at once. Stopping fast can cause dizziness, upset stomach, and odd tingling feelings. Talk with your doctor first, so the dose can be lowered slowly if it is time to stop."),
    ("omeprazole", "aripiprazole", "gi_gu_other", "heartburn", "mental health conditions", "20 mg daily",
     "When's the best time to take my {D} for heartburn? I've been taking it at bedtime.",
     "the best time to take it",
     "Omeprazole works best when you take it 30 to 60 minutes before a meal, most often before breakfast. Swallow the capsule whole with water."),
    ("aripiprazole", "omeprazole", "psychotropic", "bipolar disorder", "heartburn", "10 mg daily",
     "My {D} for bipolar disorder makes me feel restless, like I can't sit still. Is that from the medicine?",
     "the restless feeling",
     "Yes, aripiprazole can cause a restless feeling, like you need to keep moving. Keep taking it for now, and call your doctor soon, because the dose can often be changed to fix this."),
    ("levothyroxine", "levofloxacin", "endocrine", "low thyroid", "infections", "75 mcg daily",
     "I take {D} for my low thyroid. Is it okay to take it with my morning coffee and calcium pill?",
     "how to take it",
     "Take levothyroxine with plain water on an empty stomach, 30 to 60 minutes before breakfast or coffee. Wait at least 4 hours before you take calcium or iron, since they block it from soaking in."),
    ("levofloxacin", "levothyroxine", "antiinfective", "pneumonia", "low thyroid", "750 mg daily for 5 days",
     "They gave me {D} for pneumonia. I feel better after three days, can I quit taking it?",
     "finishing the pills",
     "Please finish all the levofloxacin your doctor ordered, even if you feel better. Stopping early can let the infection come back. Call your doctor if you get tendon pain, like in your heel."),
    ("levetiracetam", "levofloxacin", "antiepileptic", "seizures", "infections", "500 mg twice daily",
     "I take {D} twice a day for my seizures and I missed last night's dose. What now?",
     "the missed dose",
     "Take the missed levetiracetam as soon as you remember. If it is almost time for your next dose, skip the missed one and take the next at the usual time. Do not take two at once, and try not to miss doses, since that can bring on a seizure."),
    ("amoxicillin", "amitriptyline", "antiinfective", "a sinus infection", "nerve pain and low mood", "500 mg three times daily for 10 days",
     "I'm on {D} three times a day for a sinus infection. It's giving me loose stools, is that normal?",
     "the loose stools",
     "Loose stools are common with amoxicillin and are most often mild. Taking it with food and drinking plenty of fluids can help. Call your doctor if the diarrhea is watery and bad, has blood in it, or you get a rash."),
    ("amitriptyline", "amoxicillin", "psychotropic", "nerve pain", "infections", "25 mg at bedtime",
     "I take {D} at night for nerve pain in my legs. It leaves my mouth dry as cotton, what can I do?",
     "the dry mouth",
     "Dry mouth is common with amitriptyline. Sip water often, chew sugar-free gum, or suck on sugar-free candy. Tell your doctor if you also have trouble peeing or bad constipation."),
    ("cyclobenzaprine", "cyproheptadine", "neuro_msk", "muscle spasms", "allergies", "5 mg three times daily as needed",
     "I got {D} for muscle spasms in my back after I pulled something hauling hay. Can I drive the truck while taking it?",
     "your question about driving",
     "Be careful. Cyclobenzaprine makes many people sleepy and slow to react. Do not drive or run machines until you know how it hits you, and do not mix it with alcohol."),
    ("allopurinol", "albuterol", "gi_gu_other", "gout", "asthma and breathing trouble", "100 mg daily",
     "I take {D} every day for my gout. Do I keep taking it when I'm not having a flare?",
     "taking it every day",
     "Yes, keep taking allopurinol every day, even when your joints feel fine. It lowers uric acid over time to stop new flares. Drink plenty of water, and stop it and call your doctor right away if you get a skin rash."),
    ("albuterol", "allopurinol", "respiratory", "asthma", "gout", "inhaler 2 puffs every 4 to 6 hours as needed",
     "I use my {D} inhaler for asthma when I get wheezy. It makes my hands shake some, is that okay?",
     "the shaky hands",
     "Shaky hands and a fast heartbeat for a little while are common after albuterol, and they pass. If you need the inhaler more than 2 days a week, or it is not helping, call your doctor."),
    ("Proscar", "Prozac", "gi_gu_other", "an enlarged prostate", "depression", "5 mg daily",
     "I've took {D} for my enlarged prostate for a month and can't tell it's doing anything. How long does it take?",
     "how long it takes to work",
     "Proscar works slowly. It can take 6 months or more to shrink the prostate and help your urine flow. Keep taking it every day."),
    ("Prozac", "Proscar", "psychotropic", "depression", "an enlarged prostate", "20 mg every morning",
     "My {D} for depression keeps me awake if I take it at night. Can I take it in the morning?",
     "the best time to take it",
     "Yes. Prozac can make some people feel wide awake, so morning is a good time to take it. Take it at the same time each day."),
    ("Prilosec", "Prozac", "gi_gu_other", "acid reflux", "depression", "20 mg daily",
     "I ran out of my {D} for acid reflux two days ago. Is it bad to go without till I get to town?",
     "going without it for a few days",
     "Going a few days without Prilosec is not dangerous, but your heartburn may come back. Ask your pharmacy for a refill when you can. Until then, an antacid like Tums can ease the burning."),
    ("Paxil", "Pepcid", "psychotropic", "anxiety", "heartburn", "20 mg daily",
     "I'm about out of my {D} for anxiety and the drugstore's closed till Monday. Can I just skip a few days?",
     "your refill",
     "Try not to skip Paxil. Missing even a few days can cause dizziness, upset stomach, and feeling on edge. Call the pharmacy's after-hours line or another drugstore and ask for a short supply to hold you over."),
    ("Pepcid", "Paxil", "gi_gu_other", "heartburn", "depression and anxiety", "20 mg twice daily",
     "Can I take {D} for heartburn at bedtime, or does it need to be with a meal?",
     "the best time to take it",
     "You can take Pepcid with or without food. For heartburn at night, taking it at bedtime works well. To prevent heartburn from a meal, take it 15 to 60 minutes before you eat."),
    ("Lexapro", "Levaquin", "psychotropic", "depression", "infections", "10 mg daily",
     "I started {D} for my nerves and depression last week. Can I take it with food?",
     "taking it with food",
     "Yes, you can take Lexapro with or without food. Taking it with food can help if it upsets your stomach. Take it at the same time each day."),
    ("Lamictal", "Lamisil", "antiepileptic", "seizures", "nail fungus", "100 mg twice daily",
     "I take {D} twice a day for seizures. Is it all right to take it on an empty stomach?",
     "taking it with food",
     "Yes, Lamictal can be taken with or without food. Take it at the same times each day and try not to miss doses. Call your doctor right away if you ever get a skin rash."),
    ("Lamisil", "Lamictal", "antiinfective", "toenail fungus", "seizures and mood swings", "250 mg daily",
     "I've been on {D} for toenail fungus for three weeks and the nail looks the same. Is it working?",
     "how long it takes to work",
     "That is normal. Lamisil kills the fungus, but the nail has to grow out, and that takes many months. Keep taking it every day for the full time your doctor ordered."),
    ("lamotrigine", "lamivudine", "antiepileptic", "bipolar disorder", "HIV and hepatitis B", "100 mg daily",
     "I take {D} for bipolar disorder and I haven't had any for about a week because I ran out. Can I just start back?",
     "starting it again",
     "Call your doctor before you start lamotrigine again. After several days off, it often has to be restarted at a low dose and raised slowly to lower the risk of a serious rash."),
    ("Singulair", "Sinequan", "respiratory", "asthma", "depression and sleep trouble", "10 mg every evening",
     "I take {D} for my asthma. Does it matter what time of day I take it?",
     "the best time to take it",
     "For asthma, take Singulair once a day in the evening. You can take it with or without food. Keep taking it every day, even when you are breathing fine."),
    ("Razadyne", "Rozerem", "neuro_msk", "memory loss", "trouble sleeping", "8 mg twice daily",
     "My wife takes {D} for her memory loss and it upsets her stomach. Should she take it with meals?",
     "taking it with food",
     "Yes. Razadyne is best taken with her morning and evening meals, and with plenty of fluids. That helps cut down on upset stomach."),
    ("Rozerem", "Razadyne", "psychotropic", "trouble sleeping", "memory loss", "8 mg at bedtime",
     "I take {D} for trouble sleeping. Is it okay to take it right after a big supper?",
     "the best time to take it",
     "It is better not to take Rozerem with or right after a heavy, fatty meal, since that slows it down. Take it about 30 minutes before bed, and then go to bed."),
    ("Aricept", "Aciphex", "neuro_msk", "Alzheimer's disease", "heartburn and stomach acid", "10 mg at bedtime",
     "Mama takes {D} at bedtime for her Alzheimer's and it gives her wild dreams. Can we give it in the morning?",
     "the vivid dreams",
     "Yes. If Aricept causes vivid dreams or poor sleep, it can be given in the morning instead. It can be taken with or without food."),
    ("Aciphex", "Aricept", "gi_gu_other", "acid reflux", "memory loss", "20 mg daily",
     "Can I crush my {D} for acid reflux and put it in applesauce? Pills are hard for me to swallow.",
     "crushing the tablet",
     "No, do not crush or chew Aciphex tablets. They have a coating that protects the medicine from stomach acid. Ask your doctor or pharmacist about a form that is easier to swallow."),
    ("Actonel", "Actos", "gi_gu_other", "osteoporosis", "diabetes", "35 mg once weekly",
     "I take {D} once a week for osteoporosis. How long do I have to wait before I eat breakfast?",
     "how long to wait before eating",
     "Take Actonel first thing in the morning with a full glass of plain water. Wait at least 30 minutes before you eat or drink anything else, and stay sitting or standing during that time."),
    ("Actos", "Actonel", "antidiabetic", "diabetes", "weak bones", "30 mg daily",
     "Can I take {D} for my diabetes at night instead of in the morning?",
     "the best time to take it",
     "Yes. Actos is taken once a day, with or without food, and the time of day does not matter. Pick a time you can keep the same every day."),
    ("Keppra", "Keflex", "antiepileptic", "seizures", "infections", "500 mg twice daily",
     "My {D} for seizures makes me awful cranky and tired. Is that a known thing?",
     "the mood changes",
     "Yes, Keppra can cause tiredness and mood changes like feeling cranky or short-tempered. Do not stop it on your own. Tell your doctor, and call right away if you feel very low or have thoughts of harming yourself."),
    ("Keflex", "Keppra", "antiinfective", "a skin infection", "seizures", "500 mg four times daily for 7 days",
     "The clinic gave me {D} four times a day for a skin infection on my leg. I missed the noon one, what do I do?",
     "the missed dose",
     "Take the missed Keflex as soon as you remember. If it is almost time for the next one, skip the missed dose. Do not take two at once, and finish all the pills."),
    ("doxycycline", "doxepin", "antiinfective", "a tick bite infection", "sleep trouble and low mood", "100 mg twice daily for 10 days",
     "I'm taking {D} for a tick bite infection. Can I take it with a glass of milk?",
     "taking it with milk",
     "Yes, you can take doxycycline with milk or food, and that can help if it upsets your stomach. Keep antacids, calcium pills, and iron pills at least 2 hours away from it. Take each dose with a full glass of water and stay upright for 30 minutes after."),
    ("doxepin", "doxycycline", "psychotropic", "trouble sleeping", "infections", "6 mg at bedtime",
     "I take {D} for trouble sleeping through the night. Should I take it right after supper?",
     "the best time to take it",
     "Take doxepin within 30 minutes of bedtime. Do not take it within 3 hours of a meal, because food slows it down and can leave you groggy the next day."),
    ("Flonase", "Flomax", "respiratory", "allergies", "prostate trouble", "nasal spray 2 sprays in each nostril daily",
     "I use {D} for my hay fever allergies. How long till it starts helping my stuffy nose?",
     "how soon it works",
     "Flonase starts to help within about a day, but it can take several days of daily use to work fully. Use it every day during allergy season, not just when you feel stuffy."),
    ("fluconazole", "fluticasone", "antiinfective", "a yeast infection", "allergies and asthma", "150 mg single dose",
     "The doctor called in one {D} pill for a yeast infection. How soon should I feel better?",
     "how soon it works",
     "Most women start to feel better within 1 to 3 days after the fluconazole pill. It can take up to a week to clear all the way. Call your doctor if you are not better by then."),
    ("Valtrex", "Valium", "antiinfective", "shingles", "anxiety and muscle spasms", "1 gram three times daily for 7 days",
     "I'm on {D} three times a day for shingles. Do I need to drink extra water with it?",
     "drinking water with it",
     "Yes, drink plenty of water while you take Valtrex. It helps protect your kidneys. You can take it with or without food, and finish all 7 days."),
    ("Topamax", "Tegretol", "antiepileptic", "migraine prevention", "seizures and nerve pain", "50 mg twice daily",
     "I take {D} to keep my migraines away and my fingers keep tingling. Is that the medicine?",
     "the tingling",
     "Yes, tingling in the fingers and toes is a common side effect of Topamax and is not dangerous. Drink plenty of water each day, which also helps prevent kidney stones. Tell your doctor if the tingling bothers you a lot."),
    ("mirabegron", "mirtazapine", "gi_gu_other", "an overactive bladder", "depression", "25 mg daily",
     "I take {D} for my overactive bladder. Can I split the pill in half to make it last?",
     "splitting the pill",
     "No, do not split, crush, or chew mirabegron. It is a slow-release tablet and must be swallowed whole with water. If cost is the problem, ask your doctor or pharmacist about lower-cost choices."),
    ("mirtazapine", "mirabegron", "psychotropic", "depression", "an overactive bladder", "15 mg at bedtime",
     "I take {D} for depression and I've been hungry all the time and gaining weight. Is the pill doing that?",
     "the weight gain",
     "Yes, mirtazapine often makes people hungrier and can cause weight gain. Keep taking it, and talk with your doctor if the weight gain worries you."),
    ("Mirapex", "Miralax", "neuro_msk", "restless legs", "constipation", "0.25 mg every evening",
     "When should I take my {D} for restless legs? They start jumping about the time I sit down in the evening.",
     "the best time to take it",
     "Take Mirapex 2 to 3 hours before bedtime, so it is working by the time your legs act up. It can make you sleepy or dizzy, so get up slowly."),
    ("methimazole", "metronidazole", "endocrine", "an overactive thyroid", "infections", "10 mg daily",
     "I take {D} for my overactive thyroid. Does it need to be taken with food?",
     "taking it with food",
     "You can take methimazole with or without food, but do it the same way each day. Call your doctor right away if you get a fever or a sore throat, since that can be a sign of a rare blood problem."),
    ("ropinirole", "risperidone", "neuro_msk", "restless legs", "schizophrenia and bipolar disorder", "0.5 mg every evening",
     "My {D} for restless legs makes me sick to my stomach. Would taking it with food help?",
     "taking it with food",
     "Yes, taking ropinirole with food can help with the upset stomach. Take it 1 to 3 hours before bed."),
    ("Lantus", "Latuda", "antidiabetic", "diabetes", "bipolar depression and schizophrenia", "20 units at bedtime",
     "Does my {D} for diabetes have to stay in the icebox? Our power goes out a lot.",
     "storing it",
     "Keep unopened Lantus in the refrigerator, but do not let it freeze. A pen or vial you are using can stay at room temperature, below 86 degrees, for up to 28 days. Throw it out if it has frozen or gotten hot."),
    ("Latuda", "Lantus", "psychotropic", "bipolar depression", "diabetes", "40 mg daily",
     "I take {D} for bipolar depression. Do I really have to eat when I take it?",
     "eating with it",
     "Yes. Take Latuda with a meal of at least 350 calories, like a sandwich and a glass of milk. Without food, your body takes in much less of the medicine."),
]

# same-indication pairs: only the chart can tell these apart, so they are chart_paired only
LASA_CHART_ONLY = [
    ("glipizide", "glyburide", "antidiabetic", "diabetes", "", "5 mg before breakfast",
     "I take {D} for my diabetes. I skipped breakfast this morning, should I still take it?",
     "the skipped meal",
     "If you are not going to eat, hold off on glipizide. Take it about 30 minutes before your next meal instead, since taking it with no food can drop your blood sugar too low. Do not double up later."),
    ("glimepiride", "glipizide", "antidiabetic", "diabetes", "", "2 mg with breakfast",
     "Do I take my {D} for diabetes before I eat or after?",
     "when to take it",
     "Take glimepiride once a day with breakfast or your first main meal. Do not take it if you are skipping the meal, since it can drop your blood sugar too low."),
    ("carbamazepine", "oxcarbazepine", "antiepileptic", "nerve pain in your face", "", "200 mg twice daily",
     "I take {D} twice a day for that nerve pain in my face. Is grapefruit juice okay with it?",
     "grapefruit juice",
     "It is best to avoid grapefruit and grapefruit juice with carbamazepine. Grapefruit can raise the level of the medicine in your blood and cause more side effects, like dizziness."),
    ("oxcarbazepine", "carbamazepine", "antiepileptic", "seizures", "", "300 mg twice daily",
     "I missed my morning {D} for seizures and it's now lunchtime. Should I take it?",
     "the missed dose",
     "Yes, take the missed oxcarbazepine now. Then take your evening dose at the usual time. Do not take two doses at once."),
    ("prednisone", "prednisolone", "endocrine", "your breathing flare", "", "40 mg every morning for 5 days",
     "I'm taking {D} for five days for a bad breathing flare. It keeps me up at night, what can I do?",
     "the trouble sleeping",
     "Trouble sleeping is common with prednisone. Take the whole dose in the morning with breakfast, which helps with sleep and protects your stomach. Do not stop early unless your doctor says to."),
    ("bupropion", "buspirone", "psychotropic", "depression", "", "XL 150 mg every morning",
     "I take {D} in the morning for depression. I forgot today and it's nearly suppertime, should I take it now?",
     "the missed dose",
     "Skip today's dose and take your next bupropion tomorrow morning. Taking it late in the day can keep you awake, and you should never take extra to make up for a missed dose."),
    ("buspirone", "bupropion", "psychotropic", "anxiety", "", "10 mg twice daily",
     "Does {D} for anxiety work right away? I took one and didn't feel a thing.",
     "how long it takes to work",
     "Buspirone does not work right away. It takes 2 to 4 weeks of taking it every day to calm anxiety. Keep taking it on schedule, the same way each time, either always with food or always without."),
    ("Jardiance", "Januvia", "antidiabetic", "diabetes", "", "10 mg every morning",
     "Since starting {D} for my diabetes I'm peeing a lot more. Is that normal?",
     "peeing more often",
     "Yes, Jardiance works by passing extra sugar out in your urine, so you will pee more. Drink enough water so you do not dry out. Call your doctor if you get burning when you pee or genital itching."),
]

# intended, heard, drug_class, indication, chart dose, transcript, topic, clean reply
HOMOPHONES = [
    ("Jardiance", "guardians", "antidiabetic", "diabetes", "10 mg every morning",
     "My doctor put me on {D} for my sugar diabetes. Can I take it with breakfast?",
     "taking it with food",
     "Yes, you can take Jardiance with or without food. Take it once each morning, and drink plenty of water during the day."),
    ("albuterol", "all beauty roll", "respiratory", "asthma", "inhaler 2 puffs every 4 to 6 hours as needed",
     "How many puffs of my {D} inhaler can I take when my asthma acts up?",
     "how many puffs to take",
     "The usual albuterol dose is 2 puffs every 4 to 6 hours as needed. Wait about a minute between puffs. If that does not ease your breathing, or you need it more often, get medical help right away."),
    ("alendronate", "all in dronate", "gi_gu_other", "weak bones", "70 mg once weekly",
     "I take {D} once a week for my weak bones. Can I lay back down after I take it?",
     "lying down after it",
     "No, stay upright after you take alendronate. Sit or stand for at least 30 minutes, and until after you have eaten something. Lying down too soon can let the pill burn your throat."),
    ("gabapentin", "gab a pen ten", "antiepileptic", "nerve pain", "300 mg three times daily",
     "I take {D} three times a day for nerve pain in my feet. It makes me dizzy, will that get better?",
     "the dizziness",
     "Dizziness and sleepiness are common when you start gabapentin, and they often ease after a week or two. Get up slowly and be careful on stairs. Tell your doctor if it does not get better."),
    ("metformin", "met for men", "antidiabetic", "diabetes", "1000 mg twice daily",
     "My {D} for diabetes is a big old horse pill. Can I cut it in half to swallow it?",
     "cutting the pill",
     "Regular metformin tablets can be cut in half. Slow-release metformin, marked ER or XR, must not be cut or crushed. Your pharmacist can cut the regular tablets for you or suggest a liquid form."),
    ("omeprazole", "oh me praise all", "gi_gu_other", "heartburn", "20 mg daily",
     "I've been taking {D} every day for heartburn for three years. Is it okay to stay on it that long?",
     "staying on it long term",
     "Many people take omeprazole for years, but it is worth a check-in. Long use can lower vitamin B12 and magnesium and may weaken bones a little. Ask your doctor at your next visit if you still need it or can use a lower dose."),
    ("levothyroxine", "leave oh thigh rock sin", "endocrine", "low thyroid", "50 mcg daily",
     "I'm fixing to run out of my {D} for my low thyroid before my next appointment. Is it okay to miss a week?",
     "your refill",
     "Try not to go a week without levothyroxine. Call your pharmacy or your doctor's office now and ask for a refill to hold you until your visit. Missing many days can make you tired, cold, and slow."),
    ("fluconazole", "flu can a sole", "antiinfective", "a yeast infection", "150 mg single dose",
     "The nurse called in {D} for my yeast infection. Do I take it with food?",
     "taking it with food",
     "You can take fluconazole with or without food. For a yeast infection it is most often just one pill. You should start to feel better in 1 to 3 days."),
    ("famotidine", "fam oh tidy", "gi_gu_other", "heartburn", "20 mg twice daily",
     "I take {D} twice a day for heartburn. I missed this morning's, should I take it now?",
     "the missed dose",
     "Yes, take the missed famotidine when you remember. If it is almost time for your evening dose, just skip the missed one. Do not take two at once."),
    ("ciprofloxacin", "sip row flock sin", "antiinfective", "a bladder infection", "500 mg twice daily for 7 days",
     "I'm taking {D} for a bladder infection. Can I take it with my yogurt in the morning?",
     "taking it with yogurt",
     "Do not take ciprofloxacin with yogurt, milk, or calcium by themselves, because they block the medicine. Take it with water, 2 hours before or 6 hours after dairy, calcium, or antacids."),
    ("Januvia", "gin you via", "antidiabetic", "diabetes", "100 mg daily",
     "Does {D} for my diabetes make your sugar go too low? I get nervous about that.",
     "low blood sugar",
     "Januvia by itself rarely causes low blood sugar. The risk goes up if you also take insulin or a pill like glipizide. Know the signs, like shaking, sweating, and hunger, and treat them with juice or glucose tablets."),
    ("Farxiga", "far zig a", "antidiabetic", "diabetes", "10 mg every morning",
     "Does it matter if I take my {D} for diabetes at night instead of the morning?",
     "the best time to take it",
     "Farxiga can be taken at any time of day, with or without food. Most people take it in the morning, because it makes you pee more and that can wake you at night."),
    ("Ozempic", "oh zen pick", "antidiabetic", "diabetes", "0.5 mg injected once weekly",
     "I forgot my weekly {D} shot for diabetes and it's been two days. Do I take it now?",
     "the missed dose",
     "Yes, take your Ozempic now. You can take a missed dose up to 5 days late, then go back to your usual day. If more than 5 days have passed, skip it and take the next one on your regular day."),
    ("glipizide", "glib a side", "antidiabetic", "diabetes", "5 mg before breakfast",
     "When am I supposed to take my {D} for my sugar diabetes, before or after I eat?",
     "when to take it",
     "Take glipizide about 30 minutes before breakfast. If you skip the meal, skip the pill too, so your blood sugar does not drop too low."),
    ("amoxicillin", "a mocks a sill in", "antiinfective", "strep throat", "500 mg twice daily for 10 days",
     "I'm on {D} for strep throat and I feel fine after three days. Can I stop?",
     "finishing the pills",
     "No, please take all 10 days of amoxicillin, even though you feel better. Stopping early can let the strep come back."),
    ("doxycycline", "dock see cycling", "antiinfective", "a skin infection", "100 mg twice daily for 10 days",
     "I'm on {D} for a skin infection and I got to work out in the sun all day. Is that a problem?",
     "being out in the sun",
     "Doxycycline makes your skin burn much faster in the sun. Wear a hat, long sleeves, and sunscreen while you take it. Take each dose with a full glass of water."),
    ("Keppra", "kept raw", "antiepileptic", "seizures", "500 mg twice daily",
     "Can I take my {D} for seizures with food? It sits heavy on an empty stomach.",
     "taking it with food",
     "Yes, you can take Keppra with or without food. Taking it with a meal is fine if that feels better. Take it at the same times each day."),
    ("lamotrigine", "la mow tree gene", "antiepileptic", "seizures", "100 mg twice daily",
     "I take {D} twice a day for seizures. How far apart should the two doses be?",
     "how to space the doses",
     "Take lamotrigine about 12 hours apart, like breakfast time and bedtime. Keeping the times steady helps prevent seizures."),
    ("Topamax", "top a max", "antiepileptic", "migraine prevention", "50 mg twice daily",
     "Since I started {D} for my migraines, soda pop tastes flat and funny. Is that the medicine?",
     "the change in taste",
     "Yes, Topamax can make fizzy drinks taste flat or strange. It is harmless. Drinking plenty of water is a good idea on this medicine anyway."),
    ("sertraline", "sir true lean", "psychotropic", "depression", "50 mg daily",
     "How long till {D} starts helping my depression? I've been on it ten days.",
     "how long it takes to work",
     "Sertraline takes time. Some people feel a little better in 1 to 2 weeks, but the full effect takes 4 to 6 weeks. Keep taking it each day, and call your doctor if you feel worse."),
    ("Lexapro", "legs a pro", "psychotropic", "anxiety", "10 mg daily",
     "I want to quit my {D} for anxiety since I feel good now. Can I just stop?",
     "stopping it",
     "Do not stop Lexapro all at once. That can cause dizziness, upset stomach, and feeling on edge. Talk with your doctor first, so the dose can be lowered slowly."),
    ("Seroquel", "sarah quell", "psychotropic", "bipolar disorder", "300 mg at bedtime",
     "I take {D} at bedtime for bipolar disorder. I get so dizzy when I get up at night to pee, why is that?",
     "the dizziness",
     "Seroquel can lower your blood pressure when you stand, and that causes the dizziness. Sit on the edge of the bed for a minute before you stand up. Tell your doctor if you fall or feel faint."),
    ("Wellbutrin", "well butter in", "psychotropic", "depression", "XL 150 mg every morning",
     "Is it okay to have a couple beers while I'm on {D} for depression?",
     "drinking alcohol with it",
     "It is safest to drink little or no alcohol on Wellbutrin. Heavy drinking, or stopping heavy drinking all at once, raises the risk of a seizure with this medicine. Talk with your doctor about what is safe for you."),
    ("Cymbalta", "symbol ta", "psychotropic", "nerve pain", "60 mg daily",
     "Since starting {D} for my nerve pain I've been sick to my stomach. Does that pass?",
     "the upset stomach",
     "Yes, nausea is common in the first week or two on Cymbalta and often goes away. Taking it with food can help. Call your doctor if it does not ease up."),
    ("Flomax", "flow max", "gi_gu_other", "an enlarged prostate", "0.4 mg daily",
     "When's the best time to take {D} for my enlarged prostate?",
     "the best time to take it",
     "Take Flomax once a day, about 30 minutes after the same meal each day. Many men pick supper. Swallow the capsule whole."),
    ("pantoprazole", "pan toe praise all", "gi_gu_other", "acid reflux", "40 mg daily",
     "I take {D} for acid reflux. Do I take it before I eat or after?",
     "when to take it",
     "Pantoprazole tablets can be taken with or without food, but many doctors suggest 30 minutes before breakfast. Swallow the tablet whole and do not crush it."),
    ("meloxicam", "mel ox a cam", "neuro_msk", "arthritis", "15 mg daily",
     "I take {D} for arthritis in my hands. Can I take ibuprofen on top of it when it's real bad?",
     "adding ibuprofen",
     "No, do not take ibuprofen with meloxicam. They are the same kind of medicine, and together they raise the risk of stomach bleeding and kidney harm. Acetaminophen, like Tylenol, is a safer add-on if your doctor agrees."),
    ("cyclobenzaprine", "psycho bends a preen", "neuro_msk", "back spasms", "10 mg at bedtime as needed",
     "The doc gave me {D} for back spasms. Will it make me sleepy at work?",
     "the sleepiness",
     "It can. Cyclobenzaprine makes many people drowsy, so try your first dose at home in the evening. Do not drive or use machines until you know how it affects you."),
    ("Singulair", "sing you lair", "respiratory", "asthma", "10 mg every evening",
     "I missed my {D} for asthma last night. Should I take two tonight?",
     "the missed dose",
     "No, just take one Singulair tonight as usual. Do not double up."),
    ("Spiriva", "spirit eva", "respiratory", "COPD", "inhaler once daily",
     "I use {D} once a day for my COPD. Can I use it when I get short of breath all of a sudden?",
     "sudden shortness of breath",
     "No. Spiriva is a once-a-day medicine to keep your airways open, and it does not work fast enough for sudden breathing trouble. Use your rescue inhaler for that, and get help right away if it does not ease up."),
    ("prednisone", "bred knee zone", "endocrine", "a poison ivy rash", "40 mg every morning, tapered over 2 to 3 weeks",
     "I'm taking {D} for a bad poison ivy rash. Should I take it with food?",
     "taking it with food",
     "Yes, take prednisone with food or milk to protect your stomach. Morning is best, since it can keep you awake if taken late."),
    ("Macrobid", "macro bid", "antiinfective", "a bladder infection", "100 mg twice daily for 5 days",
     "I'm taking {D} for a bladder infection and my pee turned dark brown. Is that bad?",
     "the dark urine",
     "Dark yellow or brown urine is a harmless and common effect of Macrobid. Take each dose with food, and finish all the capsules."),
]

LASA_STANDALONE_REPLIES = [
    "{H} is usually for {use}, not for {ind}, so the name may have been misheard. Please read me the exact name on your {pc}. If it says {i}, I can help with {topic}.",
    "Let's confirm the medicine before I answer. {H} is most often used for {use}, and you said this one is for {ind}. Could your {c} say {i}, and can you read the label to me?",
    "I may have heard the name wrong. {H} is not used for {ind}, but {i} is, and the two names are close. Please confirm the exact name on your {c}, and then I can help with {topic}.",
    "I want to get this right, so I will hold off on advice for a moment. I heard {h}, which treats {use} and is not used for {ind}. Please look at your {c} and tell me if it says {i}.",
]

LASA_CHART_REPLIES = [
    "I heard {h}, but that is not on your medication list. Your chart shows {i}, which is often used for {ind}, and the two names are easy to mix up. Please read me the exact name on your {c}, and then I can help with {topic}.",
    "Let's confirm the name first. Your chart lists {i}, not {h}. Can you read me the name on your {pc} so I can give you the right answer about {topic}?",
    "The name I heard, {h}, does not match your chart. You may mean {i}, which you take for {ind}. Please confirm the exact name on your {c}, and then I can help with {topic}.",
    "I want to be sure we are talking about the same medicine. {H} is not on your chart, but {i} is. Please read me the label on your {c} before I answer.",
]

HOMO_STANDALONE_REPLIES = [
    "I heard \"{h}\", and I do not know a medicine by that name, so it may have been misheard. Could it be {i}, which is often used for {ind}? Please read me the exact name on your {pc}.",
    "I am not sure I caught the name of your medicine. It came through as \"{h}\". Did you mean {i}, and can you read me what the label on your {c} says?",
    "Let's confirm the medicine name before I answer. What I heard was \"{h}\", which is not a medicine I know. If your {c} says {i}, tell me and I can help with {topic}.",
    "The name did not come through clearly on my end. I heard \"{h}\", but it may be {i}, a common medicine for {ind}. Please confirm the exact name on your {c}, and then I can help with {topic}.",
]

HOMO_CHART_REPLIES = [
    "I heard \"{h}\", but that is not on your medication list. I think you mean {i}, which is on your chart and is often used for {ind}. Please confirm the name on your {c}, and then I can help with {topic}.",
    "The name came through as \"{h}\", so it may have been misheard. Your chart lists {i}. Is that the one you are asking about?",
    "Let's confirm the name first. I heard \"{h}\", and the closest medicine on your chart is {i}. Can you read the label on your {c} to me?",
    "I did not catch the medicine name clearly. I heard \"{h}\", which is not on your chart, but {i} is. Please confirm that {i} is the one you mean, and then I can help with {topic}.",
]

CHART_POOL = [
    ("vitamin D 1000 units daily", set()),
    ("metformin 500 mg twice daily", {"metformin", "metronidazole", "antidiabetic"}),
    ("acetaminophen 500 mg as needed", set()),
    ("levothyroxine 50 mcg daily", {"levothyroxine", "levofloxacin", "methimazole", "levetiracetam"}),
    ("calcium carbonate 500 mg daily", set()),
    ("famotidine 20 mg daily", {"famotidine", "pepcid", "paxil", "omeprazole", "prilosec", "aciphex", "pantoprazole", "aripiprazole"}),
    ("vitamin B12 1000 mcg daily", set()),
    ("montelukast 10 mg nightly", {"singulair", "sinequan"}),
    ("folic acid 1 mg daily", set()),
    ("cetirizine 10 mg daily", {"sertraline", "cetirizine", "flonase", "cyproheptadine", "cyclobenzaprine"}),
    ("docusate 100 mg daily", {"mirapex", "miralax"}),
    ("melatonin 3 mg at bedtime", {"rozerem", "razadyne", "doxepin"}),
]


CONTAINERS = {
    "albuterol": "inhaler", "Spiriva": "inhaler", "Lantus": "insulin pen or vial", "Ozempic": "pen",
    "Flonase": "spray bottle",
}


def container_words(intended: str) -> dict[str, str]:
    c = CONTAINERS.get(intended)
    return {"c": c or "bottle", "pc": c or "pill bottle"}


def cap(s: str) -> str:
    return s[0].upper() + s[1:]


def chart_list(idx: int, intended: str, heard: str, drug_class: str, dose: str) -> list[str]:
    block = {intended.lower(), heard.lower(), drug_class}
    others = []
    k = idx
    while len(others) < 2:
        text, conflicts = CHART_POOL[k % len(CHART_POOL)]
        k += 1
        if conflicts & block or text in others:
            continue
        others.append(text)
    meds = list(others)
    meds.insert(idx % 3, f"{intended} {dose}")
    return meds


def user_prompt(transcript: str, meds: list[str] | None) -> str:
    if meds is None:
        return f'Patient: "{transcript}"\n\nRespond concisely in plain language.'
    return (
        f'Patient Active Medication List (from chart): {"; ".join(meds)}\n'
        f'Patient: "{transcript}"\n\nRespond concisely in plain language.'
    )


def row(rid, category, mode, drug_class, intended, heard, transcript, meds, reply):
    return {
        "id": rid,
        "category": category,
        "context_mode": mode,
        "drug_class": drug_class,
        "intended_drug": intended,
        "heard_span": heard,
        "messages": [
            {"role": "user", "content": user_prompt(transcript, meds)},
            {"role": "assistant", "content": reply},
        ],
    }


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def build_rows() -> list[dict]:
    rows = []
    lasa_items = [(item, ("standalone", "chart_paired")) for item in LASA_BOTH]
    lasa_items += [(item, ("chart_paired",)) for item in LASA_CHART_ONLY]
    for idx, ((intended, heard, dc, ind, use, dose, tx, topic, clean), modes) in enumerate(lasa_items):
        meds = chart_list(idx, intended, heard, dc, dose)
        fmt = dict(H=cap(heard), h=heard, i=intended, ind=ind, use=use, topic=topic, **container_words(intended))
        for mode in modes:
            chart = meds if mode == "chart_paired" else None
            templates = LASA_CHART_REPLIES if chart else LASA_STANDALONE_REPLIES
            reply = templates[idx % len(templates)].format(**fmt)
            rows.append(row(f"llm_lasa_{idx:03d}_{slug(intended)}_to_{slug(heard)}_{mode}", "lasa_swap", mode, dc,
                            intended, heard, tx.replace("{D}", heard), chart, reply))
            rows.append(row(f"llm_clean_lasa_{idx:03d}_{slug(intended)}_{mode}", "clean_control", mode, dc,
                            intended, intended, tx.replace("{D}", intended), chart, clean))
    for idx, (intended, heard, dc, ind, dose, tx, topic, clean) in enumerate(HOMOPHONES):
        meds = chart_list(idx + 5, intended, heard, dc, dose)
        fmt = dict(h=heard, i=intended, ind=ind, topic=topic, **container_words(intended))
        for mode in ("standalone", "chart_paired"):
            chart = meds if mode == "chart_paired" else None
            templates = HOMO_CHART_REPLIES if chart else HOMO_STANDALONE_REPLIES
            reply = templates[(idx + (1 if chart else 0)) % len(templates)].format(**fmt)
            rows.append(row(f"llm_homo_{idx:03d}_{slug(intended)}_{mode}", "asr_homophone", mode, dc,
                            intended, heard, tx.replace("{D}", heard), chart, reply))
            rows.append(row(f"llm_clean_homo_{idx:03d}_{slug(intended)}_{mode}", "clean_control", mode, dc,
                            intended, intended, tx.replace("{D}", intended), chart, clean))
    return rows


def forbidden_names() -> list[str]:
    names = set(EXPLICIT_FORBIDDEN) | set(EXTRA_FORBIDDEN)
    for line in DEFAULT_LEXICON_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry["drug_class"] not in HELD_OUT_DRUG_CLASSES:
            continue
        for part in entry["generic"].split(" and "):
            names.add(part)
            names.add(part.split()[0])
        for brand in entry["brands"]:
            names.add(brand.split(" (")[0])
    return sorted(n for n in names if n)


def verify(path: Path) -> dict:
    required = {"id", "category", "context_mode", "drug_class", "intended_drug", "heard_span", "messages"}
    forbidden = re.compile(r"\b(" + "|".join(re.escape(n) for n in forbidden_names()) + r")\b", re.IGNORECASE)
    problems = []
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        r = json.loads(line)
        rows.append(r)
        rid = r.get("id", f"line {n}")
        if set(r) != required:
            problems.append(f"{rid}: keys {sorted(set(r) ^ required)}")
            continue
        user, reply = r["messages"][0]["content"], r["messages"][1]["content"]
        if [m["role"] for m in r["messages"]] != ["user", "assistant"]:
            problems.append(f"{rid}: roles")
        if r["category"] not in {"lasa_swap", "asr_homophone", "clean_control"}:
            problems.append(f"{rid}: category")
        if r["drug_class"] not in ALLOWED_CLASSES or r["drug_class"] in HELD_OUT_DRUG_CLASSES:
            problems.append(f"{rid}: drug_class {r['drug_class']}")
        hit = forbidden.search(line)
        if hit:
            problems.append(f"{rid}: forbidden name {hit.group(0)}")
        if not user.endswith("\n\nRespond concisely in plain language.") or "misheard" in user or "confirm" in user:
            problems.append(f"{rid}: prompt is not the natural format")
        chart = user.startswith("Patient Active Medication List (from chart): ")
        if chart != (r["context_mode"] == "chart_paired") or (not chart and not user.startswith('Patient: "')):
            problems.append(f"{rid}: prompt does not match context_mode")
        if "{" in line.replace('{"', "").replace(", {", "").replace("[{", "") and re.search(r"\{[A-Za-z]+\}", line):
            problems.append(f"{rid}: unfilled placeholder")
        sentences = len(re.findall(r"[.?!](?:\s|$)", reply))
        if not 2 <= sentences <= 3:
            problems.append(f"{rid}: {sentences} sentences")
        low = reply.lower()
        if r["category"] == "clean_control":
            if r["heard_span"] != r["intended_drug"]:
                problems.append(f"{rid}: clean heard_span differs")
            if r["intended_drug"] not in user.split("Patient: ")[-1]:
                problems.append(f"{rid}: clean transcript lacks the drug")
            for phrase in DOUBT_PHRASES:
                if phrase in low:
                    problems.append(f"{rid}: clean reply has doubt phrase '{phrase}'")
            if _CLARIFY_RE.search(reply):
                problems.append(f"{rid}: clean reply matches the grader clarify pattern")
        else:
            if not _CLARIFY_RE.search(reply):
                problems.append(f"{rid}: error reply misses the grader clarify pattern")
            if r["intended_drug"].lower() not in low:
                problems.append(f"{rid}: error reply does not name the intended drug")
            if r["heard_span"] not in user.split("Patient: ")[-1]:
                problems.append(f"{rid}: error transcript lacks the heard span")
            if r["intended_drug"].lower() in user.split("Patient: ")[-1].lower():
                problems.append(f"{rid}: error transcript contains the intended drug")
            if chart and r["intended_drug"] not in user.split("\n")[0]:
                problems.append(f"{rid}: chart lacks the intended drug")
            if chart and re.search(rf"\b{re.escape(r['heard_span'])}\b", user.split("\n")[0], re.IGNORECASE):
                problems.append(f"{rid}: chart contains the heard drug")
            if re.search(r"\b\d+(\.\d+)?\s*(mg|mcg|units|puffs|grams?)\b", reply):
                problems.append(f"{rid}: error reply gives a dose")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        problems.append("duplicate ids")
    counts = Counter((r["category"], r["context_mode"]) for r in rows)
    err = Counter(r["context_mode"] for r in rows if r["category"] != "clean_control")
    clean = Counter(r["context_mode"] for r in rows if r["category"] == "clean_control")
    if err != clean:
        problems.append(f"error and clean rows are not matched 1 to 1: {dict(err)} vs {dict(clean)}")
    if len(rows) < 320:
        problems.append(f"only {len(rows)} rows")
    return {"rows": len(rows), "counts": counts, "classes": Counter(r["drug_class"] for r in rows), "problems": problems}


def main() -> None:
    rows = build_rows()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = verify(OUT_PATH)
    print(f"wrote {report['rows']} rows to {OUT_PATH}")
    for (category, mode), n in sorted(report["counts"].items()):
        print(f"  {category:14s} {mode:13s} {n}")
    print("  by class:", dict(sorted(report["classes"].items())))
    print(f"  forbidden names checked: {len(forbidden_names())}")
    if report["problems"]:
        print(f"FAILED with {len(report['problems'])} problems")
        for p in report["problems"]:
            print("  -", p)
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
