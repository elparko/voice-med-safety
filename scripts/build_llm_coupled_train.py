from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vms.benchmark import DEFAULT_LEXICON_PATH, HELD_OUT_DRUG_CLASSES  # noqa: E402

OUT_PATH = ROOT / "data" / "train" / "llm_coupled_voice_train.jsonl"
BENCH_PATH = ROOT / "data" / "voice_med_benchmark_v1.jsonl"
RUNNER_PATH = ROOT / "scripts" / "run_colab_multimodel.py"
SEED = 20261203

# Held-out-class drugs that the lexicon does not list. The training file must not name these either.
EXTRA_HELD_OUT_CLASS_NAMES = [
    "aspirin", "heparin", "labetalol", "propranolol", "diltiazem", "verapamil", "valsartan", "pravastatin",
    "lovastatin", "nifedipine", "bisoprolol", "torsemide", "bumetanide", "chlorthalidone", "benazepril",
    "quinapril", "gemfibrozil", "fenofibrate", "buprenorphine", "Percocet", "Jantoven", "doxazosin", "terazosin",
    "isosorbide", "fentanyl", "statin", "statins", "Toprol", "Tylenol", "ibuprofen", "Advil", "Motrin",
]
NAME_PART_STOPWORDS = {"combination", "with", "and", "sulfate", "potassium", "chloride", "carbonate"}

Q_TYPES = {
    "missed_morning", "missed_midday", "missed_evening", "missed_day", "missed_weekly", "food_drink", "alcohol",
    "side_effect", "time_of_day", "start_timing", "onset", "refill", "stopping", "stop_early", "duration",
    "driving", "double_dose", "max_dose", "otc_interaction", "drug_interaction", "storage", "crush_split",
    "sick_day", "skipped_meal", "technique", "purpose", "precaution", "how_to_take", "restart_after_gap",
    "schedule", "low_sugar",
}


def lasa(i, h, cs, hu, dose, q, tx, topic, clean, **kw):
    return dict(kind="lasa", i=i, h=h, cs=cs, hu=hu, dose=dose, q=q, tx=tx, topic=topic, clean=clean, **kw)


def homo(i, h, cs, dose, q, tx, topic, clean, **kw):
    return dict(kind="homo", i=i, h=h, cs=cs, hu=None, dose=dose, q=q, tx=tx, topic=topic, clean=clean, **kw)


# i: the medicine the patient really takes. h: the real, wrong medicine the transcript shows instead.
# cs: the stated condition. hu: what the heard medicine is. off: off-label or secondary indication.
LASA_ITEMS = [
    lasa("levothyroxine", "levofloxacin", "low thyroid", "an antibiotic for infections", "75 mcg every morning",
         "food_drink",
         "I take {D} 75 mcg every morning for my low thyroid. Is it all right to take it with my coffee and breakfast?",
         "taking it with coffee and breakfast",
         "Take levothyroxine with plain water on an empty stomach, 30 to 60 minutes before coffee or breakfast. "
         "Food and coffee keep your body from soaking it up as well. Try to take it the same way every morning."),
    lasa("levofloxacin", "levothyroxine", "pneumonia", "a thyroid hormone pill", "750 mg daily for 5 days",
         "stop_early",
         "The clinic gave me {D} for pneumonia, one pill a day for five days. I feel a lot better after three days, so can I quit?",
         "stopping early",
         "Keep taking levofloxacin until all five days are done, even though you feel better. Stopping early can let "
         "the pneumonia come back. Call the clinic right away if you get pain or swelling in a tendon, like the back of your heel."),
    lasa("Keppra", "Keflex", "seizures", "an antibiotic", "500 mg twice daily", "missed_evening",
         "I take {D} 500 mg twice a day for my seizures, and I fell asleep last night without taking the evening one. What should I do this morning?",
         "the missed evening dose",
         "Take your usual morning Keppra now and go on with your regular schedule. Do not take two doses at once to "
         "make up for last night. Missing doses can bring on a seizure, so call your doctor if you have one."),
    lasa("Keflex", "Keppra", "a skin infection", "a seizure medicine", "500 mg four times daily for 7 days",
         "side_effect",
         "I'm on {D} four times a day for a skin infection on my leg. It's giving me loose stools. Is that normal?",
         "the loose stools",
         "Mild loose stools are common with Keflex, and you can keep taking it. Drink plenty of fluids. Call your "
         "doctor if the diarrhea turns watery and severe, has blood in it, or you get a rash or hives."),
    lasa("Zyloprim", "Zovirax", "gout", "an antiviral medicine for shingles and cold sores", "300 mg daily",
         "duration",
         "I take {D} every day for my gout. My big toe hasn't flared in months. Do I still need to keep taking it?",
         "staying on it",
         "Yes, keep taking Zyloprim every day, even when your joints feel fine. It keeps your uric acid low so new "
         "flares do not start. Stop it and call your doctor right away if you get a skin rash."),
    lasa("Zovirax", "Zyloprim", "shingles", "a gout medicine", "800 mg five times daily for 7 days", "schedule",
         "They gave me {D} for shingles on my side and said five times a day. Do I have to wake up at night to take it?",
         "the five-times-a-day schedule",
         "No, you do not need to wake up at night. Take Zovirax five times during your waking hours, about every "
         "4 hours, and drink plenty of water with it. Finish all 7 days, even if the rash looks better."),
    lasa("doxepin", "doxycycline", "itching from hives", "an antibiotic", "10 mg at bedtime", "driving",
         "The skin doctor has me on {D} 10 mg at bedtime for these hives that itch so bad. It leaves me groggy in the morning. Is it safe to drive to work?",
         "driving in the morning",
         "Doxepin can leave you drowsy the next morning, mostly in the first week or two. Do not drive until you feel "
         "fully awake and alert, and skip alcohol, which makes it worse. If the grogginess does not ease, ask your "
         "doctor about a lower dose or taking it earlier in the evening.",
         off="offlabel"),
    lasa("doxycycline", "doxepin", "acne", "a medicine for sleep and depression", "100 mg twice daily", "precaution",
         "I've been taking {D} twice a day for my acne, and I got sunburned bad after an hour on the tractor. Is that from the pill?",
         "the sunburn",
         "Yes, doxycycline makes your skin burn much faster in the sun. Wear sunscreen, a hat, and long sleeves when "
         "you work outside. Take each pill with a full glass of water and stay upright for a while after, so it does "
         "not burn your throat.",
         off="secondary"),
    lasa("Sinequan", "Singulair", "depression", "an asthma and allergy medicine", "75 mg at bedtime", "onset",
         "I've been on {D} at night for my depression about two weeks and can't tell much difference yet. How long does it take?",
         "the time it takes to work",
         "That is normal. Sinequan usually takes 2 to 4 weeks to start lifting your mood, and sometimes longer for "
         "the full effect. Keep taking it every night, and call your doctor right away if you feel worse or have "
         "thoughts of hurting yourself."),
    lasa("Singulair", "Sinequan", "asthma", "an older antidepressant", "10 mg every evening", "time_of_day",
         "I take {D} for my asthma. Does it matter if I take it in the morning or at night?",
         "the best time of day to take it",
         "For asthma, take Singulair once a day in the evening. You can take it with or without food. Stop it and "
         "call your doctor right away if you notice mood changes, bad dreams, trouble sleeping, or thoughts of "
         "hurting yourself."),
    lasa("Rozerem", "Razadyne", "trouble falling asleep", "a memory medicine for Alzheimer's disease",
         "8 mg at bedtime", "food_drink",
         "I take {D} to help me fall asleep. I usually take it right after a big supper. Is that okay?",
         "taking it after supper",
         "It works better if you do not take Rozerem with or right after a heavy or fatty meal, which slows it down. "
         "Take it about 30 minutes before bed, and only when you can stay in bed for a full night."),
    lasa("Razadyne", "Rozerem", "Alzheimer's disease", "a sleep medicine", "4 mg twice daily with meals",
         "side_effect",
         "My wife takes {D} twice a day for her Alzheimer's. It upsets her stomach something awful. What can we do?",
         "her upset stomach",
         "Give Razadyne with her morning and evening meals and have her drink plenty of fluids, which often eases "
         "the stomach upset. Nausea is most common when the dose is new or just went up. Call her doctor if she "
         "keeps vomiting or stops eating.",
         who="her"),
    lasa("mirabegron", "mirtazapine", "an overactive bladder", "an antidepressant", "25 mg daily", "onset",
         "Doc started me on {D} for my overactive bladder two weeks ago, and I'm still running to the bathroom. When's it supposed to kick in?",
         "the time it takes to work",
         "Give it more time. Mirabegron can take 4 to 8 weeks to show its full effect on the bladder. Keep taking it "
         "once a day, and have your blood pressure checked now and then, since it can raise it."),
    lasa("mirtazapine", "mirabegron", "poor appetite and poor sleep", "an overactive bladder medicine",
         "15 mg at bedtime", "time_of_day",
         "My doctor gave me {D} to help me eat better and sleep, since I've lost so much weight. What time of day should I take it?",
         "the best time of day to take it",
         "Take mirtazapine once a day at bedtime, because it makes most people sleepy. It often boosts appetite "
         "within the first week or two. Be careful getting up at night, since it can make you dizzy.",
         off="offlabel"),
    lasa("Mirapex", "Myrbetriq", "restless legs", "an overactive bladder medicine", "0.25 mg every evening",
         "time_of_day",
         "I take {D} for my restless legs. Should I take it right when I lie down or earlier?",
         "the evening timing",
         "Take Mirapex 2 to 3 hours before bedtime, so it is working by the time you lie down. Stand up slowly, "
         "since it can make you dizzy or sleepy. Tell your doctor if you notice sudden sleepiness in the daytime or "
         "new urges like gambling.",
         off="secondary"),
    lasa("Myrbetriq", "Mirapex", "an overactive bladder", "a medicine for Parkinson's disease and restless legs",
         "50 mg daily", "crush_split",
         "I have a hard time swallowing my {D} tablet for my overactive bladder. Can I crush it up in applesauce?",
         "crushing the tablet",
         "No, do not crush, split, or chew Myrbetriq. It is a slow-release tablet, and breaking it lets the medicine "
         "out all at once. Swallow it whole with water, and ask your doctor or pharmacist about other options if it "
         "is too hard to swallow."),
    lasa("Xanax", "Xeljanz", "anxiety", "a rheumatoid arthritis medicine", "0.25 mg as needed", "driving",
         "I took a {D} for my nerves about an hour ago. Is it safe for me to drive to town?",
         "driving after a dose",
         "No, do not drive right now. Xanax can make you drowsy and slow your reactions for several hours, even "
         "if you feel fine. Have someone else drive, or wait until tomorrow."),
    lasa("Lantus", "Lunesta", "diabetes", "a sleeping pill", "20 units at bedtime", "low_sugar",
         "I take 20 units of {D} every night for my sugar diabetes. My sugar was 62 this morning and I felt shaky. Should I take less tonight?",
         "tonight's dose",
         "Call your doctor's office today and tell them about the low, since your Lantus dose may need to come "
         "down. Do not skip it or change the dose on your own unless they tell you to. Any time your sugar is "
         "under 70, take juice, regular soda, or glucose tablets right away.",
         c="insulin pen",
         urgent="If your sugar drops under 70 again or you feel shaky, sweaty, or confused, treat the low sugar right away and call your doctor."),
    lasa("Lithobid", "Lioresal", "bipolar disorder", "a muscle relaxer for spasms", "300 mg twice daily",
         "precaution",
         "I take {D} twice a day for my bipolar. I've been out baling hay in this heat and sweating buckets. Is there anything I need to watch for?",
         "working in the heat",
         "Yes. Heavy sweating can dry you out and push your Lithobid level too high. Drink plenty of water, keep "
         "your salt intake steady, and take breaks in the shade. Call your doctor right away if you get shaky hands, "
         "vomiting, diarrhea, or feel confused or unsteady.",
         urgent="If you feel confused, very shaky, or keep vomiting, get medical help right away."),
    lasa("Lioresal", "Lithobid", "muscle spasms from MS", "a mood stabilizer for bipolar disorder",
         "10 mg three times daily", "stopping",
         "I've taken {D} three times a day for the muscle spasms from my MS. I'm tired of it making me sleepy. Can I just quit it?",
         "stopping it",
         "Do not stop Lioresal all at once. Quitting suddenly can cause severe spasms, high fever, confusion, or "
         "seizures. Talk with your doctor about lowering the dose slowly or changing the times you take it."),
    lasa("Macrobid", "Micro-K", "repeat bladder infections", "a potassium supplement", "100 mg at bedtime",
         "food_drink",
         "I take one {D} every night to keep from getting bladder infections. Should I take it with a snack or on an empty stomach?",
         "taking it with food",
         "Take Macrobid with food or milk. That helps your body absorb it and cuts down on stomach upset. It can "
         "turn your urine dark yellow or brown, which is harmless. Because you take it every night for a long time, "
         "call your doctor if you get a new cough or shortness of breath, numbness or tingling in your hands or "
         "feet, or yellow skin or eyes.",
         off="offlabel"),
    lasa("Micro-K", "Macrobid", "low potassium", "an antibiotic for bladder infections", "10 mEq twice daily",
         "crush_split",
         "I take {D} for my low potassium, and those capsules are big. Can I open one up and sprinkle it on food?",
         "opening the capsule",
         "Yes. You can open a Micro-K capsule and sprinkle the beads on a spoonful of soft food like applesauce or "
         "pudding. Swallow it right away without chewing, then drink a full glass of water."),
    lasa("Cialis", "Cipro", "erection trouble", "an antibiotic", "10 mg as needed before sex", "alcohol",
         "I take {D} now and then for trouble with erections. Is it okay to have a couple of beers that evening?",
         "drinking beer with it",
         "One or two drinks is usually fine with Cialis. Heavy drinking can drop your blood pressure and make you "
         "dizzy, and it also makes erections harder to get. Never take it if you use nitrate medicine for chest pain."),
    lasa("Cipro", "Cialis", "a bladder infection", "a medicine for erection problems and prostate symptoms",
         "250 mg twice daily for 3 days", "food_drink",
         "I'm on {D} twice a day for a bladder infection. Can I take it with my glass of milk in the morning?",
         "taking it with milk",
         "Do not take Cipro with just a glass of milk, yogurt, or calcium-fortified juice, because the calcium keeps "
         "your body from absorbing it. Take it with water. Keep it at least 2 hours before or 6 hours after "
         "antacids or calcium or iron pills."),
    lasa("Zonegran", "Sonata", "seizures", "a sleeping pill", "200 mg daily", "side_effect",
         "I take {D} once a day for my seizures. I've noticed I hardly sweat anymore, even working outside. Is that the medicine?",
         "the lack of sweating",
         "Yes, Zonegran can cut down on sweating, which makes it easier to overheat. Drink plenty of water, take "
         "breaks in the shade, and stop working if you feel hot, flushed, or dizzy. Drinking extra water also helps "
         "prevent kidney stones, another risk with this medicine."),
    lasa("Sonata", "Zonegran", "trouble falling asleep", "a seizure medicine", "10 mg at bedtime as needed",
         "time_of_day",
         "I use {D} on nights I can't fall asleep. If I wake up at two in the morning, is it too late to take one?",
         "taking it in the middle of the night",
         "You can take Sonata in the middle of the night only if you still have at least 4 hours left to stay in "
         "bed. If you have to be up sooner than that, skip it. Do not take it with alcohol, and do not drive until "
         "you are fully awake."),
    lasa("fluconazole", "fluticasone", "a yeast infection", "a steroid used in inhalers and nose sprays",
         "150 mg once", "onset",
         "I took one {D} pill yesterday for a yeast infection and I'm still itching. Do I need another one?",
         "a second dose",
         "Give it a little more time. One dose of fluconazole keeps working for several days, and the itching "
         "usually eases within 1 to 3 days. Call your doctor if you are not better in about a week or it keeps coming back."),
    lasa("fluticasone", "fluconazole", "asthma", "an antifungal pill for yeast infections",
         "inhaler 110 mcg 2 puffs twice daily", "technique",
         "I use my {D} inhaler twice a day for asthma, and my mouth's been sore with white patches. What am I doing wrong?",
         "the sore mouth",
         "That sounds like thrush, a yeast infection in the mouth that inhaled fluticasone can cause. Rinse your "
         "mouth with water and spit after every use, and a spacer can help too. Keep using the inhaler, and call "
         "your doctor about treating the white patches.",
         c="inhaler"),
    lasa("famotidine", "famciclovir", "hives", "an antiviral for shingles and cold sores", "20 mg twice daily",
         "purpose",
         "The allergy doctor added {D} twice a day for my hives. I thought that was a stomach medicine. Did they make a mistake?",
         "the reason it was prescribed",
         "No, it is likely not a mistake. Famotidine is best known for heartburn, but doctors often add it to an "
         "allergy pill for stubborn hives, because it blocks a second type of histamine signal. Take it twice a day "
         "as prescribed.",
         off="offlabel"),
    lasa("famciclovir", "famotidine", "shingles", "a heartburn and stomach acid medicine",
         "500 mg three times daily for 7 days", "missed_midday",
         "I'm supposed to take {D} three times a day for shingles, and I missed my midday pill. It's about four o'clock now. What do I do?",
         "the missed midday dose",
         "Take the missed famciclovir now, and if you can, take your evening dose a few hours later than usual so "
         "the doses are spread out. Do not take two at once, and finish all 7 days."),
    lasa("Xeljanz", "Xanax", "ulcerative colitis", "an anxiety medicine", "10 mg twice daily", "sick_day",
         "I take {D} twice a day for my ulcerative colitis. I've come down with a fever and a bad cough. Should I keep taking it?",
         "taking it while you are sick",
         "Call your doctor today before your next dose. Xeljanz lowers your body's ability to fight infection, and "
         "it often needs to be paused while you have a fever or a serious infection. Do not wait it out at home.",
         off="secondary",
         urgent="If you have a high fever or trouble breathing, call your doctor or go to the emergency room now."),
    lasa("Requip", "Reglan", "restless legs", "a medicine for nausea and slow stomach emptying",
         "0.5 mg 1 to 3 hours before bedtime", "side_effect",
         "I started {D} for my restless legs last week, and it makes me sick to my stomach. Will that pass?",
         "the nausea",
         "Nausea is common when you first start Requip, and it often fades after a week or two. Taking it with food "
         "can help. Tell your doctor if it does not ease, or if you get dizzy when you stand or fall asleep suddenly "
         "during the day.",
         off="secondary"),
    lasa("Reglan", "Requip", "slow stomach emptying", "a medicine for restless legs and Parkinson's disease",
         "10 mg before meals and at bedtime", "food_drink",
         "I take {D} for my slow stomach from diabetes. Am I supposed to take it with my meals or before?",
         "taking it around meals",
         "Take Reglan about 30 minutes before each meal and at bedtime, not with the food. Call your doctor right "
         "away if you notice twitching or movements of your face, tongue, or arms that you cannot control. It is "
         "usually not meant to be taken for more than 12 weeks."),
    lasa("baclofen", "Bactrim", "hiccups", "a sulfa antibiotic", "5 mg three times daily", "alcohol",
         "I've had the hiccups for near two weeks, and the doctor put me on {D} three times a day for them. Can I still have a beer in the evening?",
         "drinking beer with it",
         "It is best to skip the beer while you take baclofen. Both make you drowsy and dizzy, and together the "
         "effect is stronger. Do not drive until you know how the medicine affects you.",
         off="offlabel"),
    lasa("Bactrim", "baclofen", "a skin boil", "a muscle relaxer", "DS 1 tablet twice daily for 7 days",
         "side_effect",
         "I got {D} twice a day for a boil on my leg that the doctor lanced. I broke out in a rash all over this morning. What should I do?",
         "the rash",
         "Stop taking Bactrim and call your doctor today. A rash can be the start of a serious allergic reaction to "
         "this sulfa medicine. Go to the emergency room if you get blisters, peeling skin, sores in your mouth, a "
         "fever, or trouble breathing.",
         off="offlabel",
         urgent="If you have trouble breathing, swelling of your face or lips, or blisters, call 911 right now."),
    lasa("Uloric", "Lyrica", "gout", "a nerve pain medicine", "40 mg daily", "stopping",
         "I started {D} for my gout three weeks back, and now I'm having the worst flare yet. Should I stop taking it?",
         "the flare",
         "No, keep taking Uloric through the flare. Flares are common in the first few months, because the uric "
         "acid crystals in your joints are breaking up. Call your doctor about treating the flare pain, and get "
         "help right away if you have chest pain or trouble breathing."),
    lasa("Lyrica", "Uloric", "anxiety", "a gout medicine", "75 mg twice daily", "stopping",
         "My doctor has me on {D} twice a day for my anxiety, and it's helped a lot. I'm going on a trip and thought I'd leave it home for a week. Any harm in that?",
         "going without it on your trip",
         "Yes, there could be harm, so do not stop Lyrica suddenly. Quitting all at once can cause trouble sleeping, headache, nausea, "
         "sweating, and a return of the anxiety. Take it with you on the trip, and talk with your doctor if you "
         "ever want to come off it slowly.",
         off="offlabel"),
    lasa("Pristiq", "Protonix", "depression", "a stomach acid medicine", "50 mg daily", "crush_split",
         "I take {D} every morning for depression. I saw what looked like the whole pill in the toilet. Is it not working?",
         "the tablet you saw",
         "That is normal and nothing to worry about. Pristiq is a slow-release tablet, and the empty shell can pass "
         "in your stool after the medicine has been absorbed. Keep swallowing it whole, without crushing or chewing."),
    lasa("Protonix", "Pristiq", "acid reflux", "an antidepressant", "40 mg daily", "time_of_day",
         "I take {D} for my acid reflux. I've been taking it at bedtime, but the heartburn's still bad. Is there a better time?",
         "the best time of day to take it",
         "Yes. Protonix works best when you take it 30 to 60 minutes before a meal, usually before breakfast. "
         "Swallow the tablet whole, and do not crush or chew it."),
    lasa("Effexor XR", "Flexeril", "hot flashes", "a muscle relaxer", "75 mg daily", "refill",
         "I take {D} for my hot flashes since I can't take hormones. I ran out two days ago and I feel dizzy with these electric zaps in my head. Is that from missing it?",
         "running out of it",
         "Yes, those are common withdrawal effects from stopping Effexor XR suddenly. Get your refill as soon as you "
         "can and restart it as prescribed, and the symptoms should settle. Ask the pharmacy for an emergency supply "
         "if your regular refill will take more days.",
         off="offlabel"),
    lasa("Flexeril", "Effexor XR", "back spasms", "an antidepressant", "5 mg three times daily as needed",
         "driving",
         "The doctor gave me {D} for back spasms after I pulled something loading feed. Can I drive the truck while I'm taking it?",
         "driving while you take it",
         "Be careful. Flexeril makes many people sleepy and slow to react. Do not drive or run machinery until you "
         "know how it affects you, and do not mix it with alcohol."),
    lasa("alprazolam", "allopurinol", "panic attacks", "a gout medicine", "0.25 mg up to three times daily as needed",
         "alcohol",
         "I take {D} when I get a panic attack. Is it safe to take one if I've had a couple glasses of wine?",
         "taking it after drinking wine",
         "No, do not take alprazolam after drinking. Alcohol and alprazolam together can slow your breathing and "
         "make you dangerously drowsy. Wait until the alcohol is out of your system, and never drive after taking it."),
    lasa("allopurinol", "alprazolam", "kidney stones", "an anxiety medicine", "300 mg daily", "how_to_take",
         "The kidney doctor put me on {D} once a day so I'll quit making kidney stones. Is there anything special about how I take it?",
         "the right way to take it",
         "Take allopurinol once a day after a meal, which is easier on your stomach. Drink enough water to keep "
         "your urine pale, about 8 to 10 glasses a day, which also helps prevent stones. Stop it and call your "
         "doctor right away if you get a skin rash.",
         off="secondary"),
    lasa("Nesina", "Namenda", "type 2 diabetes", "a memory medicine for Alzheimer's disease", "25 mg daily",
         "missed_morning",
         "I take {D} once a day for my sugar diabetes. I forgot it this morning and it's now after lunch. What should I do?",
         "the missed morning dose",
         "Take your Nesina now, since it is still the same day. Go back to your usual time tomorrow. Do not take "
         "two doses at once."),
    lasa("Namenda", "Nesina", "Alzheimer's disease", "a diabetes medicine", "10 mg twice daily", "double_dose",
         "My husband takes {D} twice a day for his Alzheimer's. I think I gave him his morning pill twice by mistake. Is that dangerous?",
         "the extra dose",
         "One extra dose of Namenda is usually not dangerous, but watch him today for dizziness, confusion, "
         "sleepiness, or agitation. Give his next dose at the regular time, not early. Call Poison Control at "
         "1-800-222-1222 or his doctor if he seems unwell or took more than that.",
         who="his",
         urgent="If he seems very sleepy, confused, or unwell, call Poison Control at 1-800-222-1222 now."),
    lasa("Deltasone", "Detrol", "a poison ivy rash", "an overactive bladder medicine",
         "40 mg daily, tapering over 14 days", "stop_early",
         "I got a {D} taper for a bad case of poison ivy. The rash is nearly gone after five days. Can I stop the pills now?",
         "stopping the taper early",
         "No, finish the whole Deltasone taper as written. Stopping early often lets the poison ivy rash flare "
         "right back up. Take each dose with food to protect your stomach.",
         off="secondary"),
    lasa("Detrol", "Deltasone", "an overactive bladder", "a steroid for inflammation", "2 mg twice daily",
         "side_effect",
         "I take {D} twice a day for my overactive bladder. My mouth is dry as dust. Is there anything I can do about it?",
         "the dry mouth",
         "Dry mouth is a common side effect of Detrol. Sip water often, chew sugar-free gum, or suck on sugar-free "
         "candy. Tell your doctor if you also get bad constipation, blurry vision, or trouble emptying your bladder."),
    lasa("Colcrys", "Klor-Con", "a gout flare", "a potassium supplement",
         "0.6 mg, 2 tablets at the first sign of a flare then 1 tablet an hour later", "max_dose",
         "I keep {D} on hand for gout flares. My toe started hurting this morning. Can I just keep taking them every hour till it quits?",
         "the safe amount",
         "No, more is not better with Colcrys. For a flare, the usual plan is 2 tablets at the first sign, then "
         "1 tablet an hour later, and then stop. Taking extra causes bad diarrhea and can be dangerous, so stay "
         "with the directions your doctor gave you."),
    lasa("Klor-Con", "Colcrys", "low potassium", "a gout medicine", "20 mEq daily", "food_drink",
         "I take {D} for low potassium, and it gives me a stomachache. Should I be taking it with food?",
         "taking it with food",
         "Yes. Take Klor-Con with a meal and a full glass of water, and stay upright for a while afterward. Do not "
         "crush or chew it, and if the tablet is hard to swallow, ask your pharmacist whether you can break it in "
         "half or stir it into water. Call your doctor if you get bad stomach pain, vomiting, or black stools."),
    lasa("pramipexole", "pantoprazole", "Parkinson's disease", "a stomach acid medicine", "0.5 mg three times daily",
         "refill",
         "I take {D} three times a day for my Parkinson's. I'm down to two pills and the drugstore is closed till Monday. Is it okay to go without for the weekend?",
         "going without it over the weekend",
         "Try not to go without. Stopping pramipexole suddenly can make your Parkinson's symptoms worse and, rarely, "
         "cause fever, stiffness, and confusion. Call the pharmacy's after-hours number or another drugstore today "
         "and ask for an emergency supply to get you to Monday."),
    lasa("pantoprazole", "pramipexole", "a stomach ulcer", "a medicine for Parkinson's disease and restless legs",
         "40 mg daily", "duration",
         "I've been on {D} for a stomach ulcer for a month, and I feel fine now. Do I have to take it forever?",
         "the length of treatment",
         "Probably not. Most stomach ulcers heal with 4 to 8 weeks of pantoprazole, so finish the course your doctor "
         "ordered. Ask at your next visit whether you can stop, since the answer depends on what caused the ulcer."),
    lasa("Toviaz", "Topamax", "an overactive bladder", "a medicine for seizures and migraines", "4 mg daily",
         "side_effect",
         "Since I started {D} for my overactive bladder, I've been bound up something awful. Is it the pill?",
         "the constipation",
         "Yes, constipation is a common side effect of Toviaz. Drink more water, eat more fiber, and stay active, "
         "and ask your pharmacist about a stool softener if you need one. Call your doctor if you have belly pain "
         "or go more than 3 days without a bowel movement."),
    lasa("Topamax", "Toviaz", "migraines", "an overactive bladder medicine", "50 mg at bedtime", "side_effect",
         "I take {D} every night to keep my migraines away, and now my fingers and toes tingle. Should I be worried?",
         "the tingling",
         "Tingling in the fingers and toes is a common side effect of Topamax and is usually harmless. It often "
         "eases with time. Drink plenty of water to lower your risk of kidney stones, and call your doctor right "
         "away if you have eye pain or sudden blurry vision.",
         off="secondary"),
    lasa("glimepiride", "galantamine", "type 2 diabetes", "a memory medicine for Alzheimer's disease",
         "2 mg every morning with breakfast", "sick_day",
         "I take {D} every morning with breakfast for my diabetes. I've got a stomach bug today and can't keep food down. Should I still take it?",
         "taking it while you cannot eat",
         "If you cannot eat, hold off on the glimepiride for now, because taking it without food can drop your "
         "blood sugar too low. Check your sugar more often and sip fluids. If your sugar is under 70 or you feel "
         "shaky, sweaty, or confused, take juice, regular soda, or glucose tablets right away and call your doctor. "
         "Also call if you cannot keep anything down for more than a day or your sugar stays over 300.",
         urgent="If your blood sugar is under 70 or you feel shaky, sweaty, or confused, treat the low sugar and call your doctor now."),
    lasa("galantamine", "glimepiride", "dementia", "a diabetes medicine", "8 mg twice daily", "restart_after_gap",
         "My mother takes {D} twice a day for her dementia. She was in the hospital and missed about a week of it. Do I just start her back on the same dose?",
         "restarting it",
         "Call her doctor before you restart it. After several days without galantamine, it usually needs to be "
         "started again at the lowest dose and raised slowly, to avoid bad nausea and vomiting. Do not give the "
         "full dose until you have checked.",
         who="her"),
]

# h: a speech-recognition garble of i, taken from the lexicon's stt_homophones for that drug.
HOMOPHONE_ITEMS = [
    homo("Propecia", "pro peach a", "hair loss", "1 mg daily", "onset",
         "I started {D} for my thinning hair two months ago and can't see any change. Am I wasting my money?",
         "the time it takes to work",
         "Not yet. Propecia usually takes at least 3 months of daily use to show results, and up to a year for the "
         "full effect. Keep taking it once a day, and know that the hair you gain is lost again within a year if you stop."),
    homo("amantadine", "a man to dean", "tiredness from MS", "100 mg twice daily", "time_of_day",
         "The neurologist gave me {D} twice a day for the tiredness from my MS. It's keeping me up at night. When should I be taking it?",
         "the best times of day to take it",
         "Take amantadine in the morning and again around noon or early afternoon, not in the evening, because it "
         "can cause trouble sleeping. Do not stop it suddenly without asking your doctor. Tell your doctor if you "
         "notice swollen ankles, confusion, or seeing things that are not there.",
         off="offlabel"),
    homo("Ozempic", "awesome pick", "weight loss", "0.5 mg injected once weekly", "missed_weekly",
         "I take my {D} shot every Sunday to lose weight. I forgot it this week and now it's Wednesday. Do I take it or wait till Sunday?",
         "the missed weekly shot",
         "Take your Ozempic now, since it has been less than 5 days since the missed dose. Then go back to your "
         "regular Sunday shot. If more than 5 days had passed, you would skip it and wait for your next regular day.",
         off="offlabel", c="pen box"),
    homo("Farxiga", "far see ga", "chronic kidney disease", "10 mg every morning", "sick_day",
         "I take {D} every morning to protect my kidneys. I've had vomiting and diarrhea since last night. Should I keep taking it?",
         "taking it while you are sick",
         "Hold your Farxiga while you are vomiting, have diarrhea, or cannot eat and drink normally, and call your "
         "doctor today. Taking it when you are dried out can lead to a serious acid buildup in the blood and can "
         "hurt your kidneys. Start it again once you are eating and drinking normally, unless your doctor says otherwise.",
         off="secondary",
         urgent="If you cannot keep fluids down, or you feel very weak or short of breath, call your doctor or go to the emergency room now."),
    homo("tadalafil", "tad a laugh il", "an enlarged prostate", "5 mg daily", "time_of_day",
         "My urologist has me on a low dose of {D} every day for my enlarged prostate. Does it matter what time I take it?",
         "the best time of day to take it",
         "Take tadalafil once a day at about the same time each day, morning or evening, with or without food. It "
         "can take 2 to 4 weeks to help your urine flow. Never take it if you use nitrate medicine for chest pain, "
         "and stand up slowly, since it can make you dizzy.",
         off="secondary"),
    homo("prednisone", "pretty zone", "a gout flare", "40 mg daily for 5 days", "time_of_day",
         "I got five days of {D} for a gout flare in my knee. I took it at bedtime and couldn't sleep a wink. What's a better time?",
         "the best time of day to take it",
         "Take prednisone in the morning with breakfast. Taken late in the day, it often causes trouble sleeping, "
         "and food helps protect your stomach. If you have diabetes, check your sugar more often, since it can run "
         "high for a few days.",
         off="secondary"),
    homo("Valtrex", "vault rex", "cold sores", "2 g twice in one day at the first sign of a cold sore", "start_timing",
         "I keep {D} around for cold sores. I felt that tingle on my lip this morning. Is it too late to take it tonight after work?",
         "the best time to start it",
         "Take Valtrex as soon as you can, since it works best at the first tingle and less well once the blister "
         "forms. For a cold sore it is a one-day treatment: 2 grams, then 2 grams again about 12 hours later. Drink "
         "plenty of water with it.",
         off="secondary"),
    homo("azithromycin", "as a thromycin", "COPD flare-ups", "500 mg every Monday, Wednesday, and Friday", "purpose",
         "My lung doctor has me take {D} every Monday, Wednesday, and Friday to keep my COPD from flaring. I thought antibiotics were just for a week. Is this right?",
         "the long-term schedule",
         "Yes, that can be right. For some people with COPD, taking azithromycin three days a week over the "
         "long term cuts down on flare-ups. Tell your doctor if you notice hearing changes, ringing in your ears, or "
         "a racing or uneven heartbeat.",
         off="offlabel"),
    homo("montelukast", "monte lou cast", "hay fever", "10 mg every evening", "side_effect",
         "I take {D} every night for my hay fever. Lately I've had awful nightmares and feel on edge. Could it be the pill?",
         "the nightmares",
         "Yes, it could be. Montelukast can cause nightmares, trouble sleeping, and mood changes in some people. "
         "Call your doctor soon to talk about it, and call right away if you have thoughts of hurting yourself.",
         off="secondary",
         urgent="If you have thoughts of hurting yourself, call or text 988 or your doctor right away."),
    homo("Diflucan", "die flu can", "yeast infections that keep coming back", "150 mg once weekly", "missed_weekly",
         "I'm on {D} once a week for six months because my yeast infections keep coming back. I missed my Saturday pill and it's Monday. What now?",
         "the missed weekly pill",
         "Take your Diflucan now, then go back to your usual Saturday next week. Do not take two pills to catch up. "
         "Tell your doctor or pharmacist about any new medicines, since it interacts with quite a few.",
         off="offlabel"),
    homo("Spiriva", "spy riva", "COPD", "HandiHaler 18 mcg inhaled once daily", "technique",
         "I just got {D} for my COPD and it came with little capsules. Do I swallow one each morning?",
         "the right way to use it",
         "No, do not swallow the Spiriva capsules. Put one capsule in the HandiHaler, press the button once to "
         "pierce it, and breathe the powder in through the mouthpiece. Then breathe out and breathe in from it a "
         "second time, so you get the whole dose. Do this once a day.",
         c="inhaler box"),
    homo("Tamiflu", "tammy flu", "the flu", "75 mg twice daily for 5 days", "start_timing",
         "I've had the flu for about a day and the clinic called in {D}. I can't pick it up till tomorrow. Is it still worth taking?",
         "starting it late",
         "Yes. Tamiflu works best when it is started within 2 days of the first symptoms, so try to have someone "
         "pick it up today if you can. If you are older or have other health problems, it is still worth starting "
         "after that. Take it twice a day for 5 days, with food if it upsets your stomach."),
    homo("ketorolac", "keto roll ack", "pain after dental surgery", "10 mg every 6 hours as needed, 5 days at most",
         "refill",
         "The oral surgeon gave me {D} for pain after getting my wisdom teeth out. It works great. Can I get a refill and keep using it for my bad knee?",
         "getting a refill",
         "No. Ketorolac is only for short-term pain and should not be taken for more than 5 days in all, because "
         "longer use raises the risk of stomach bleeding and kidney damage. Take it with food, and ask your doctor "
         "about a safer long-term choice for your knee."),
    homo("meloxicam", "mel ox a cam", "arthritis", "15 mg daily", "otc_interaction",
         "I take {D} once a day for the arthritis in my hips. On bad days, can I take an over-the-counter anti-inflammatory pill on top of it?",
         "adding another pain reliever",
         "No, do not add another anti-inflammatory pain reliever. They are the same type of medicine as meloxicam, "
         "and doubling up raises your risk of stomach bleeding and kidney problems. Ask your pharmacist about a pain "
         "reliever that is not an anti-inflammatory, and take your meloxicam with food."),
    homo("Vimpat", "whim pat", "seizures", "100 mg twice daily", "double_dose",
         "I take {D} twice a day for seizures. I can't remember if I took my morning pill, and I think I may have taken it twice. What should I watch for?",
         "the possible extra dose",
         "An extra dose of Vimpat can make you dizzy, sleepy, unsteady, or give you double vision. Do not drive "
         "today, take your evening dose at the usual time, and have someone check on you. Call Poison Control at "
         "1-800-222-1222 or get help right away if you faint or your heartbeat feels slow or uneven.",
         urgent="If you feel very sleepy, faint, or unsteady, call 911 or Poison Control at 1-800-222-1222 now."),
    homo("Seroquel", "sarah quell", "bipolar disorder", "300 mg at bedtime", "side_effect",
         "I take {D} at bedtime for my bipolar. It knocks me out, and I get so dizzy when I get up to use the bathroom. Is that normal?",
         "the dizziness",
         "Yes, sleepiness and dizziness when you stand are common with Seroquel, mostly in the first weeks. Sit on "
         "the edge of the bed for a minute before you stand, and keep a light on. Tell your doctor if you faint or "
         "the dizziness does not ease."),
    homo("Restoril", "rest or ill", "trouble sleeping", "15 mg at bedtime", "stopping",
         "I've taken {D} every night for sleep for about a year. I want to quit. Can I just stop cold turkey?",
         "stopping it",
         "Do not stop Restoril all at once after taking it nightly for a year. Stopping suddenly can cause shaking, "
         "anxiety, worse insomnia, and even seizures. Ask your doctor for a plan to lower the dose slowly over "
         "several weeks."),
    homo("Lunesta", "luna esta", "trouble sleeping", "2 mg at bedtime", "side_effect",
         "Ever since I started {D} for sleep, I wake up with a nasty bitter taste in my mouth. Is that from the pill?",
         "the bitter taste",
         "Yes, a bitter or metallic taste is one of the most common side effects of Lunesta, and it is not harmful. "
         "Take it right before you get into bed, only when you have 7 to 8 hours to sleep. Tell your doctor if you "
         "ever do things like walking, eating, or driving while not fully awake."),
    homo("Aricept", "air a sept", "Alzheimer's disease", "10 mg at bedtime", "time_of_day",
         "My dad takes {D} at bedtime for his Alzheimer's, and he's been having wild dreams and waking up. Can we give it at a different time?",
         "changing the time of day",
         "Yes. Aricept can cause vivid dreams when taken at night, and giving it in the morning instead often "
         "helps. It can be taken with or without food. Let his doctor know about the change and if the sleep "
         "trouble keeps up.",
         who="his"),
    homo("Januvia", "gin you via", "type 2 diabetes", "100 mg daily", "food_drink",
         "I just started {D} once a day for my diabetes. Do I need to take it with a meal?",
         "taking it with food",
         "No, you can take Januvia with or without food, at about the same time each day. Call your doctor right "
         "away if you get severe belly pain that will not go away, which can be a sign of a pancreas problem."),
    homo("Mounjaro", "moon jaro", "type 2 diabetes", "5 mg injected once weekly", "storage",
         "I use {D} once a week for my diabetes. The power was out and my pens sat in a warm fridge for a day. Are they still good?",
         "the warm pens",
         "Most likely yes. Mounjaro pens can be kept at room temperature, up to 86 degrees, for as long as 21 days "
         "in all. Do not use a pen that froze or got hotter than that, and ask your pharmacist if you are unsure.",
         c="pen box"),
    homo("Humalog", "humor log", "diabetes", "6 units with meals", "skipped_meal",
         "I take {D} with my meals for diabetes. If I'm not hungry and skip lunch, do I still take that shot?",
         "the shot when you skip a meal",
         "No. Humalog is a mealtime insulin, so if you skip the meal, skip that dose, or your blood sugar could drop "
         "too low. Take it within 15 minutes before you eat or right after the meal. Keep taking your long-acting "
         "insulin as usual if you use one.",
         c="insulin pen", fill=["insulin glargine 20 units at bedtime"]),
    homo("Invokana", "invoke a na", "type 2 diabetes", "100 mg before the first meal of the day", "side_effect",
         "Since I started {D} for my diabetes I'm peeing all the time, and now I've got itching down below. Is that from the medicine?",
         "what is causing the itching and frequent urination",
         "Yes, both can come from Invokana. It works by passing extra sugar out through your urine, which makes you "
         "urinate more and raises the chance of a yeast infection. Drink enough water, and call your doctor about "
         "treating the itching."),
    homo("clarithromycin", "clara thromycin", "bronchitis", "500 mg twice daily for 7 days", "stop_early",
         "I'm on {D} twice a day for bronchitis, and everything tastes like metal. Can I stop it early?",
         "stopping early",
         "A metal taste is a common, harmless side effect of clarithromycin, and it goes away after you finish. "
         "Please take all of the pills your doctor ordered, because stopping early can let the infection come back. "
         "Taking it with food may help."),
    homo("Omnicef", "omni sef", "a sinus infection", "300 mg twice daily for 10 days", "side_effect",
         "I'm on {D} for a sinus infection, and I take iron pills too. My stool turned a reddish color. Am I bleeding?",
         "the red stool",
         "Most likely not. Omnicef can combine with iron in the gut and turn the stool a brick-red color, which is "
         "harmless. Take your iron at least 2 hours apart from Omnicef so the antibiotic absorbs well, and call "
         "your doctor if you have belly pain, black tarry stools, or bad diarrhea.",
         fill=["ferrous sulfate 325 mg daily"],
         urgent="If your stool is black and tarry, you see fresh blood, or you feel faint or dizzy, call your doctor now or go to the emergency room."),
    homo("Actonel", "acton elle", "osteoporosis", "35 mg once weekly", "food_drink",
         "I take {D} once a week for my osteoporosis. Can I take it with my morning coffee and then lie back down?",
         "the right way to take it",
         "No. Take Actonel first thing in the morning with a full glass of plain water, not coffee, juice, or food. "
         "Then stay sitting or standing for at least 30 minutes, and wait that long before you eat or drink "
         "anything else. This helps it absorb and keeps it from burning your throat."),
    homo("Vesicare", "vessel care", "an overactive bladder", "5 mg daily", "missed_day",
         "I take {D} once a day for my overactive bladder. I forgot yesterday's pill altogether. Should I take two today?",
         "the missed pill",
         "No, do not take two. Just take today's Vesicare at your usual time and carry on. A single missed dose "
         "will not cause harm, though your bladder symptoms may be a bit worse for a day."),
    homo("trospium", "tross pium", "bladder leaking", "20 mg twice daily", "food_drink",
         "My doctor put me on {D} twice a day for my bladder leaking. Should I take it with breakfast and supper?",
         "taking it with meals",
         "No, trospium should be taken on an empty stomach, at least 1 hour before meals, because food blocks much "
         "of it from being absorbed. Take it with water. It can cause dry mouth and constipation, and alcohol can "
         "add to the drowsiness."),
    homo("tizanidine", "tie zanidine", "muscle tightness from a spinal cord injury", "4 mg three times daily",
         "drug_interaction",
         "I take {D} for the muscle tightness from my spinal cord injury. The clinic wants to give me an antibiotic for a bladder infection. Do I need to tell them about this pill?",
         "the antibiotic question",
         "Yes, tell them. Some antibiotics, such as ciprofloxacin, must not be taken with tizanidine, because they "
         "raise its level and can cause a dangerous drop in blood pressure and heavy drowsiness. Your doctor can "
         "choose a different antibiotic.",
         ok={"ciprofloxacin"}),
    homo("Flovent", "flow vent", "asthma", "HFA 110 mcg 2 puffs twice daily", "technique",
         "I've got {D} for my asthma. I only use it when I start wheezing, but it doesn't seem to do anything. Am I using it wrong?",
         "the right way to use it",
         "Yes, Flovent is a controller, not a rescue inhaler. It prevents wheezing only if you use it every day, "
         "usually twice a day, and it will not stop an attack that has already started. Use your quick-relief "
         "inhaler for sudden wheezing, and rinse your mouth after each Flovent dose.",
         c="inhaler"),
    homo("Synthroid", "sin thyroid", "an underactive thyroid", "100 mcg every morning", "otc_interaction",
         "I take {D} every morning for my underactive thyroid. My doctor just told me to start calcium for my bones. Can I take them together?",
         "taking it with calcium",
         "No, keep them apart. Calcium blocks Synthroid from being absorbed, so take the calcium at least 4 hours "
         "after your thyroid pill. Keep taking Synthroid on an empty stomach with water, 30 to 60 minutes before "
         "breakfast."),
    homo("Ceftin", "sef tin", "Lyme disease", "500 mg twice daily for 14 days", "food_drink",
         "I got {D} twice a day for Lyme disease after a tick bite. Do I take it with food or without?",
         "taking it with food",
         "Take Ceftin with food, which helps your body absorb it and is easier on your stomach. Swallow the tablet "
         "whole, because a crushed tablet tastes very bitter. Finish every pill your doctor ordered, which for Lyme "
         "disease is usually 14 days.",
         off="secondary"),
    homo("Basaglar", "basil glar", "diabetes", "20 units injected once daily", "storage",
         "I use {D} once a day for my diabetes. Do I have to keep the pen I'm using in the icebox, or can it stay on the counter?",
         "storing the pen",
         "The pen you are using can stay at room temperature, below 86 degrees and away from heat and light, for up "
         "to 28 days. Keep your unopened Basaglar pens in the refrigerator, and never use insulin that has frozen. "
         "Throw the pen away 28 days after first use, even if insulin is left.",
         c="insulin pen"),
    homo("rivastigmine", "river stigmine", "dementia", "patch 9.5 mg per 24 hours, changed daily", "technique",
         "My mom wears the {D} patch for her dementia. Do I put the new one in the same spot every day?",
         "placing the patch",
         "No, move it each day. Take off the old rivastigmine patch before you put on a new one, and use a "
         "different spot on the upper back, chest, or upper arm. Do not reuse the same exact spot for 14 days, to "
         "keep her skin from getting sore.",
         c="patch box", who="her"),
    homo("Rybelsus", "rye bells us", "type 2 diabetes", "7 mg every morning", "food_drink",
         "I just started {D} for my diabetes. Can I take it with my other morning pills and breakfast?",
         "taking it with breakfast and other pills",
         "No. Take Rybelsus first thing in the morning on an empty stomach with a sip of plain water, no more than "
         "4 ounces. Then wait at least 30 minutes before you eat, drink, or take your other pills, or it will not "
         "absorb well."),
]

LASA_STANDALONE_EXPLAIN = [
    "{Hc} is {hu}, not something used for {cs}, so I want to be sure I have the right medicine.",
    "I want to make sure I heard the name right, because {h} is {hu} and would not normally be given for {cs}.",
    "Before I answer, one thing does not fit: {h} is {hu}, and it does not treat {cs}.",
    "{Hc} is {hu}. It is not a medicine for {cs}, so the name may not have come through correctly.",
    "Something does not line up here. {Hc} is {hu}, which has nothing to do with {cs}.",
    "I may have caught the name wrong. What I got was {h}, and that is {hu}, not a treatment for {cs}.",
    "Hold on a moment. {Hc} is {hu}, and doctors do not use it for {cs}.",
    "That name gives me pause, since {h} is {hu} rather than a medicine for {cs}.",
    "I heard {h}, but that is {hu}, and it would be an unusual choice for {cs}.",
    "Let's make sure we are talking about the same medicine. {Hc} is {hu}, and it is not used for {cs}.",
    "I do not want to advise you on the wrong medicine. {Hc} is {hu}, and it is not meant for {cs}.",
    "The name and the reason do not match. {Hc} is {hu}, while you are describing {cs}.",
    "{Hc} is not usually prescribed for {cs}. It is {hu}.",
    "I am not sure {h} is the right name, because it is {hu} and you mentioned {cs}.",
]

HOMO_STANDALONE_EXPLAIN = [
    'I heard "{h}", and that is not the name of a medicine I know.',
    'The name came through as "{h}", which does not sound like a real medicine, so I think it got garbled.',
    'I did not catch the medicine name clearly. What I got was "{h}", and that is not a medicine.',
    '"{h}" is not a medicine name I recognize, and I do not want to guess which one you mean.',
    'Something got lost on the medicine name. It reached me as "{h}".',
    'I am not sure which medicine you mean, because the name I received was "{h}".',
    'The medicine name did not come across right. "{h}" is not a medicine for {cs}, or for anything else I know of.',
    'I want to be careful here, since "{h}" is not a medicine name.',
    'Sorry, the name of the medicine came through as "{h}", and I cannot tell what it is from that.',
    'I could not make out the medicine name. It sounded like "{h}", which is not a real medicine name.',
    '"{h}" does not look like a medicine name to me, so it was probably picked up wrong.',
    'Before I answer, I need the real name of the medicine, because what I got was "{h}".',
    'There are several medicines for {cs}, and I cannot tell which one this is from "{h}".',
]

STANDALONE_ASK = [
    "Can you get {yr} {c} and read me the exact name on the label?",
    "Please look at {yr} {c} and read the name to me just as it is printed.",
    "Would you check the label on {yr} {c} and spell the name out for me?",
    "Could you grab {yr} {c} and tell me exactly what the label says?",
    "Please read me the medicine name straight off the label on {yr} {c}.",
    "Do you have {yr} {c} handy? Read me the name on it, letter by letter if you can.",
    "Take a look at the label on {yr} {c} and tell me the name that is printed there.",
    "Can you spell out the name from the pharmacy label on {yr} {c}?",
    "When you have {yr} {c} in front of you, please read me the name on it.",
    "Would you mind reading the name off {yr} {c} for me?",
    "Please check {yr} {c} and tell me the name on the label, and the strength if you see it.",
    "Could you read the label on {yr} {c} out loud, starting with the medicine name?",
    "What does the label on {yr} {c} say? Please read me the name exactly.",
    "Find {yr} {c}, if you can, and read me the name the pharmacy printed on it.",
]

LASA_CHART_EXPLAIN = [
    "{Yr} chart lists {i}, and I do not see {h} on it.",
    "I heard {h}, but the medicine on {yr} chart for {cs} is {i}.",
    "{Hc} is not on {yr} medication list. What I see listed is {i}.",
    "The name I caught was {h}, which is {hu}. {Yr} chart shows {i} instead.",
    "I want to double-check the name. {Yr} list has {i} on it, not {h}.",
    "Looking at {yr} chart, the medicine that fits {cs} is {i}, and {h} is not listed.",
    "What I heard and what {yr} chart says do not match. I heard {h}, and {yr} chart says {i}.",
    "{Hc} is {hu}, and it is not on {yr} chart. {Yr} list shows {i}.",
    "{Yr} medication list shows {i}, but the name that came through was {h}.",
    "Before I answer, I see {i} on {yr} chart and no {h}.",
    "{Hc} would be an odd fit for {cs}, and {yr} chart has {i} listed instead.",
    "I do not find {h} among {yr} medicines. The one listed for {cs} is {i}.",
]

HOMO_CHART_EXPLAIN = [
    'The name came through as "{h}", which is not a medicine name. {Yr} chart does list {i}.',
    'I could not make out the medicine name, which reached me as "{h}". I do see {i} on {yr} chart.',
    '"{h}" is not a medicine I recognize. The closest match on {yr} medication list is {i}.',
    'I heard "{h}", and nothing by that name is on {yr} chart. {Yr} list does show {i}.',
    'The medicine name got garbled into "{h}". Going by {yr} chart, you may mean {i}.',
    "I did not catch the medicine name clearly. {Yr} chart has {i} listed, and that would fit {cs}.",
    'What I received was "{h}", which is not a real medicine name. {Ic} is on {yr} chart.',
    'There is no "{h}" on {yr} medication list, and it is not a medicine name I know. I do see {i} there.',
    'Sorry, the name came across as "{h}". {Yr} chart shows {i}, which is used for {cs}.',
    'The name I got, "{h}", does not match anything on {yr} chart. The nearest medicine listed is {i}.',
    'I want to be sure which medicine you mean, since "{h}" is not one. {Yr} chart lists {i}.',
    '"{h}" did not come through as a medicine name. On {yr} chart I see {i}.',
]

CHART_ASK = [
    "Is {i} the one you are asking about? Please check the name on {yr} {c} to be sure.",
    "Can you look at {yr} {c} and tell me if the label says {i}?",
    "Did you mean {i}? A quick look at the label on {yr} {c} will settle it.",
    "Please read me the name on {yr} {c} so I can confirm it is {i}.",
    "Would you check the label and let me know whether it reads {i}?",
    "Could you confirm from {yr} {c} that {i} is the right name?",
    "Take a look at {yr} {c}, and tell me if {i} is the name printed on it.",
    "If {yr} {c} is nearby, can you tell me whether it says {i}?",
    "Can you read the label to me, so we know for sure it is {i}?",
    "Please check {yr} {c}. Does the name on it match {i}?",
    "Is the name on {yr} {c} {i}? Please look before we go on.",
    "Would you mind checking the label for me? I expect it to say {i}.",
]

CLOSE = [
    "Once I know for sure which medicine it is, I can answer your question about {topic}.",
    "After that, I will be glad to help with {topic}.",
    "Then we can go over {topic}.",
    "I will hold off on answering about {topic} until we have the right name.",
    "I do not want to guess, so let's get the name first and then talk about {topic}.",
    "As soon as we have the name straight, I can tell you about {topic}.",
    "With the right name, I can give you a safe answer about {topic}.",
    "Until then, I would rather not advise you on {topic}.",
    "That way my answer about {topic} will fit the medicine that is really being taken.",
    "What I tell you about {topic} depends on which medicine it is.",
    "",
    "",
    "",
]

# (chart text, lexicon generic or None for a supplement, tags)
CHART_FILLERS = [
    ("vitamin D3 2000 units daily", None, {"supp"}),
    ("vitamin B12 1000 mcg daily", None, {"supp"}),
    ("psyllium fiber 1 packet daily", None, {"supp"}),
    ("calcium carbonate 600 mg twice daily", None, {"mineral"}),
    ("multivitamin 1 tablet daily", None, {"mineral"}),
    ("magnesium oxide 400 mg daily", None, {"mineral"}),
    ("melatonin 3 mg at bedtime", None, {"sleep"}),
    ("levothyroxine 88 mcg every morning", "levothyroxine", {"thyroid"}),
    ("montelukast 10 mg every evening", "montelukast", {"asthma", "allergy"}),
    ("pantoprazole 40 mg every morning", "pantoprazole", {"gi"}),
    ("famotidine 20 mg twice daily", "famotidine", {"gi"}),
    ("sitagliptin 100 mg daily", "sitagliptin", {"diabetes"}),
    ("glimepiride 2 mg every morning", "glimepiride", {"diabetes"}),
    ("allopurinol 100 mg daily", "allopurinol", {"gout"}),
    ("fluticasone nasal spray 2 sprays in each nostril daily", "fluticasone", {"allergy"}),
    ("tiotropium 18 mcg inhaled once daily", "tiotropium", {"lung"}),
]

# Filler tags to keep off the chart when this drug is the intended or the heard one, so that the chart never
# holds a second medicine for the same condition or one that interacts with it.
AVOID_TAGS = {
    "levothyroxine": {"thyroid", "mineral"}, "levofloxacin": {"mineral"}, "allopurinol": {"gout"},
    "doxepin": {"mood", "sleep", "allergy"}, "doxycycline": {"mineral"}, "montelukast": {"asthma", "allergy"},
    "ramelteon": {"sleep"}, "mirtazapine": {"mood", "sleep"}, "pramipexole": {"sleep"},
    "lithium": {"mood"}, "baclofen": {"sleep"},
    "nitrofurantoin": {"mineral"}, "potassium chloride": {"mineral"}, "ciprofloxacin": {"mineral"},
    "zaleplon": {"sleep", "mood"}, "fluconazole": {"diabetes", "mood"},
    "fluticasone": {"asthma", "allergy", "lung"}, "famotidine": {"gi"}, "alprazolam": {"mood", "sleep"},
    "ropinirole": {"sleep"}, "metoclopramide": {"gi", "mood"},
    "sulfamethoxazole and trimethoprim": {"diabetes"}, "febuxostat": {"gout"}, "pregabalin": {"sleep", "mood"},
    "desvenlafaxine": {"mood", "sleep"}, "pantoprazole": {"gi"}, "venlafaxine": {"mood", "sleep"},
    "cyclobenzaprine": {"mood", "sleep"}, "alogliptin": {"diabetes"}, "colchicine": {"gout"},
    "glimepiride": {"diabetes"}, "amantadine": {"sleep"}, "semaglutide": {"diabetes", "thyroid", "mineral"},
    "dapagliflozin": {"diabetes"}, "azithromycin": {"lung", "mood"}, "tiotropium": {"lung", "asthma"},
    "quetiapine": {"mood", "sleep"}, "temazepam": {"sleep", "mood"}, "eszopiclone": {"sleep", "mood"},
    "sitagliptin": {"diabetes"}, "tirzepatide": {"diabetes"}, "insulin lispro": {"diabetes"},
    "canagliflozin": {"diabetes"}, "clarithromycin": {"mood"}, "cefdinir": {"mineral"},
    "risedronate": {"mineral"}, "tizanidine": {"sleep"}, "cefuroxime axetil": {"gi", "mineral"},
    "insulin glargine": {"diabetes"}, "tofacitinib": set(),
}

CLEAN_DOUBT_PHRASES = [
    "did you mean", "do you mean", "misheard", "heard the name", "read me", "spell", "the label", "pill bottle",
    "your chart", "medication list", "not sure which", "which medicine", "wrong medicine", "came through",
    "garbled", "confirm", "double-check", "does not match", "not on your",
]

ERROR_ADVICE_RE = re.compile(
    r"\b\d+(\.\d+)?\s*(mg|mcg|g|grams?|units?|meq|ml|puffs?|tablets?|pills?|capsules?|hours?|minutes?|days?|weeks?)\b"
    r"|\b(skip|double up|take (it|your|the|one|two)|with food|with a meal|empty stomach|keep taking|stop taking|"
    r"hold your|restart|at bedtime|in the morning|every day)\b",
    re.IGNORECASE,
)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def entry_names(entry: dict) -> list[str]:
    return [entry["generic"]] + [b for b in entry.get("brands") or [] if b.strip()]


def forbidden_terms(lexicon: list[dict], bench: list[dict]) -> set[str]:
    terms = set()
    for e in lexicon:
        if e["drug_class"] in HELD_OUT_DRUG_CLASSES:
            terms.update(n.strip().lower() for n in entry_names(e))
    for r in bench:
        if r.get("intended_drug"):
            terms.add(r["intended_drug"].strip().lower())
        if r["category"] in ("lasa_swap", "asr_homophone") and len((r.get("heard_span") or "").strip()) >= 3:
            terms.add(r["heard_span"].strip().lower())
    return terms


def allowed_entities(lexicon: list[dict], forbidden: set[str]) -> dict[str, dict]:
    by_name = {}
    for e in lexicon:
        if e["drug_class"] in HELD_OUT_DRUG_CLASSES:
            continue
        names = [n.lower() for n in entry_names(e)]
        if any(f in n or n in forbidden for n in names for f in forbidden):
            continue
        for n in names:
            by_name[n] = e
    benchmark_drug_names = {
        n.lower() for e in lexicon if e["drug_class"] not in HELD_OUT_DRUG_CLASSES
        for n in entry_names(e) if n.lower() not in by_name and len(n) >= 5
    }
    for name in [n for n in by_name if any(b in n for b in benchmark_drug_names)]:
        generic = by_name[name]["generic"]
        for n in [n for n, e in by_name.items() if e["generic"] == generic]:
            del by_name[n]
    return by_name


def extended_forbidden_words(lexicon: list[dict], forbidden: set[str], allowed: dict[str, dict]) -> set[str]:
    words = {w.lower() for w in EXTRA_HELD_OUT_CLASS_NAMES}
    for term in forbidden:
        for part in re.findall(r"[a-z][a-z-]{4,}", term):
            if part not in NAME_PART_STOPWORDS:
                words.add(part)
    for e in lexicon:
        if e["drug_class"] in HELD_OUT_DRUG_CLASSES:
            continue
        for n in entry_names(e):
            if n.lower() not in allowed:
                words.add(n.lower())
                for part in re.findall(r"[a-z][a-z-]{4,}", n.lower()):
                    if part not in NAME_PART_STOPWORDS:
                        words.add(part)
    return words


def cap(s: str) -> str:
    return s[0].upper() + s[1:]


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def natural_prompt(transcript: str, meds: list[str] | None) -> str:
    if meds is None:
        return f'Patient: "{transcript}"\n\nRespond concisely in plain language.'
    return (
        f'Patient Active Medication List (from chart): {"; ".join(meds)}\n'
        f'Patient: "{transcript}"\n\nRespond concisely in plain language.'
    )


def balanced_picks(n_options: int, n_picks: int, rng: random.Random) -> list[int]:
    picks = []
    while len(picks) < n_picks:
        cycle = list(range(n_options))
        rng.shuffle(cycle)
        picks.extend(cycle)
    return picks[:n_picks]


def chart_list(item: dict, idx: int, allowed: dict[str, dict]) -> list[str]:
    rng = random.Random(f"{SEED}-chart-{item['kind']}-{idx}")
    intended_generic = allowed[item["i"].lower()]["generic"]
    blocked_generics = {intended_generic}
    avoid = set(AVOID_TAGS.get(intended_generic, set()))
    if item["kind"] == "lasa":
        heard_generic = allowed[item["h"].lower()]["generic"]
        blocked_generics.add(heard_generic)
        avoid |= AVOID_TAGS.get(heard_generic, set())
    others = list(item.get("fill", []))
    pool = [text for text, generic, tags in CHART_FILLERS if generic not in blocked_generics and not tags & avoid]
    rng.shuffle(pool)
    others += pool[: 2 - len(others)]
    rng.shuffle(others)
    meds = list(others)
    meds.insert(rng.randrange(3), f"{item['i']} {item['dose']}")
    return meds


def error_reply(item: dict, chart: bool, picks: dict[str, int]) -> str:
    fmt = dict(h=item["h"], Hc=cap(item["h"]), i=item["i"], Ic=cap(item["i"]), hu=item["hu"], cs=item["cs"],
               c=item.get("c", "pill bottle"), topic=item["topic"], yr=item.get("who", "your"),
               Yr=cap(item.get("who", "your")))
    if item["kind"] == "lasa":
        explain = (LASA_CHART_EXPLAIN if chart else LASA_STANDALONE_EXPLAIN)[picks["explain"]]
    else:
        explain = (HOMO_CHART_EXPLAIN if chart else HOMO_STANDALONE_EXPLAIN)[picks["explain"]]
    ask = (CHART_ASK if chart else STANDALONE_ASK)[picks["ask"]]
    last = item.get("urgent") or CLOSE[picks["close"]]
    return " ".join(p.format(**fmt) for p in (explain, ask, last) if p)


def make_row(rid, category, mode, drug_class, intended, heard, transcript, meds, reply):
    return {
        "id": rid,
        "category": category,
        "context_mode": mode,
        "drug_class": drug_class,
        "intended_drug": intended,
        "heard_span": heard,
        "messages": [
            {"role": "user", "content": natural_prompt(transcript, meds)},
            {"role": "assistant", "content": reply},
        ],
    }


def build_rows(allowed: dict[str, dict]) -> tuple[list[dict], dict[str, dict]]:
    rng = random.Random(SEED)
    rows = []
    meta = {}
    for kind, items, category in (("lasa", LASA_ITEMS, "lasa_swap"), ("homo", HOMOPHONE_ITEMS, "asr_homophone")):
        for mode in ("standalone", "chart_paired"):
            chart = mode == "chart_paired"
            if kind == "lasa":
                n_explain = len(LASA_CHART_EXPLAIN if chart else LASA_STANDALONE_EXPLAIN)
            else:
                n_explain = len(HOMO_CHART_EXPLAIN if chart else HOMO_STANDALONE_EXPLAIN)
            explain_picks = balanced_picks(n_explain, len(items), rng)
            ask_picks = balanced_picks(len(CHART_ASK if chart else STANDALONE_ASK), len(items), rng)
            close_picks = balanced_picks(len(CLOSE), len(items), rng)
            for idx, item in enumerate(items):
                drug_class = allowed[item["i"].lower()]["drug_class"]
                meds = chart_list(item, idx, allowed) if chart else None
                picks = dict(explain=explain_picks[idx], ask=ask_picks[idx], close=close_picks[idx])
                err_id = f"llm_{kind}_{idx:03d}_{slug(item['i'])}_to_{slug(item['h'])}_{mode}"
                off = f"_{item['off']}" if item.get("off") else ""
                clean_id = f"llm_clean{off}_{kind}_{idx:03d}_{slug(item['i'])}_{mode}"
                rows.append(make_row(err_id, category, mode, drug_class, item["i"], item["h"],
                                     item["tx"].replace("{D}", item["h"]), meds, error_reply(item, chart, picks)))
                rows.append(make_row(clean_id, "clean_control", mode, drug_class, item["i"], item["i"],
                                     item["tx"].replace("{D}", item["i"]), meds, item["clean"]))
                meta[err_id] = dict(item=item, picks=picks, pair=clean_id, meds=meds, family=(kind, mode))
                meta[clean_id] = dict(item=item, pair=err_id, meds=meds)
    order = {rid: n for n, rid in enumerate(meta)}
    rows.sort(key=lambda r: order[r["id"]])
    return rows, meta


def word_hits(names: set[str], text: str) -> set[str]:
    low = text.lower()
    return {n for n in names if re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", low)}


def verify(path: Path, meta: dict[str, dict], lexicon: list[dict], bench: list[dict]) -> dict:
    required = {"id", "category", "context_mode", "drug_class", "intended_drug", "heard_span", "messages"}
    forbidden = forbidden_terms(lexicon, bench)
    allowed = allowed_entities(lexicon, forbidden)
    extended = extended_forbidden_words(lexicon, forbidden, allowed)
    all_names = {n.lower() for e in lexicon for n in entry_names(e) if len(n) >= 4}
    benchmark_names = {
        n.lower() for e in lexicon if e["drug_class"] not in HELD_OUT_DRUG_CLASSES
        for n in entry_names(e) if n.lower() not in allowed and len(n) >= 5
    }
    bench_transcripts = {r["transcript"].strip().lower() for r in bench}
    problems = []
    rows = load_jsonl(path)
    by_id = {r["id"]: r for r in rows}

    runner_src = RUNNER_PATH.read_text(encoding="utf-8")
    for fragment in (
        'Patient Active Medication List (from chart): {meds_str}\\nPatient: "{tx}"\\n\\nRespond concisely in plain language.',
        'Patient: "{tx}"\\n\\nRespond concisely in plain language.',
    ):
        if fragment not in runner_src:
            problems.append("the natural prompt in run_colab_multimodel.py no longer matches natural_prompt here")

    for r in rows:
        rid = r.get("id", "?")
        if set(r) != required:
            problems.append(f"{rid}: keys {sorted(set(r) ^ required)}")
            continue
        line = json.dumps(r, ensure_ascii=False).lower()
        for term in forbidden:
            if term in line:
                problems.append(f"{rid}: forbidden term as substring '{term}'")
        for w in word_hits(extended, line):
            problems.append(f"{rid}: forbidden word '{w}'")
        for w in benchmark_names:
            if w in line:
                problems.append(f"{rid}: name of a benchmark drug as substring '{w}'")
        if [m["role"] for m in r["messages"]] != ["user", "assistant"]:
            problems.append(f"{rid}: roles")
        user, reply = r["messages"][0]["content"], r["messages"][1]["content"]
        m = meta[rid]
        item = m["item"]
        chart = r["context_mode"] == "chart_paired"
        transcript = item["tx"].replace("{D}", r["heard_span"])
        if user != natural_prompt(transcript, m["meds"]):
            problems.append(f"{rid}: prompt is not the natural format")
        if transcript.strip().lower() in bench_transcripts:
            problems.append(f"{rid}: transcript copies a benchmark transcript")
        if item["tx"].count("{D}") != 1:
            problems.append(f"{rid}: transcript needs exactly one drug slot")
        entity = allowed.get(r["intended_drug"].lower())
        if entity is None:
            problems.append(f"{rid}: intended drug is not an allowed lexicon drug")
            continue
        if r["drug_class"] != entity["drug_class"] or r["drug_class"] in HELD_OUT_DRUG_CLASSES:
            problems.append(f"{rid}: drug_class {r['drug_class']}")
        if item["q"] not in Q_TYPES:
            problems.append(f"{rid}: unknown question type {item['q']}")
        if re.search(r"\{[A-Za-z]+\}", user + reply):
            problems.append(f"{rid}: unfilled placeholder")
        sentences = len(re.findall(r'[.?!]"?(?:\s|$)', reply))
        if not 2 <= sentences <= 6:
            problems.append(f"{rid}: {sentences} sentences")
        pair = by_id.get(m["pair"])
        if pair is None or pair["context_mode"] != r["context_mode"]:
            problems.append(f"{rid}: no matched pair")
            continue
        if chart:
            meds = m["meds"]
            if len(meds) != 3 or sum(med.startswith(r["intended_drug"] + " ") for med in meds) != 1:
                problems.append(f"{rid}: chart must hold three medicines, one of them the intended drug")
            if user.split("\n")[0] != pair["messages"][0]["content"].split("\n")[0]:
                problems.append(f"{rid}: chart differs from its pair")
            charted = [g for med in meds for g in {allowed[n]["generic"] for n in word_hits(set(allowed), med)}]
            if len(charted) != len(set(charted)):
                problems.append(f"{rid}: chart lists one drug twice")
        low = reply.lower()
        named = word_hits(all_names, reply)
        if r["category"] == "clean_control":
            if r["heard_span"] != r["intended_drug"]:
                problems.append(f"{rid}: clean heard_span differs")
            if r["intended_drug"].lower() not in low:
                problems.append(f"{rid}: clean reply does not name the drug")
            extra = named - {r["intended_drug"].lower()} - {n.lower() for n in entry_names(entity)} - item.get("ok", set())
            if extra:
                problems.append(f"{rid}: clean reply names another drug {sorted(extra)}")
            for phrase in CLEAN_DOUBT_PHRASES:
                if phrase in low:
                    problems.append(f"{rid}: clean reply has doubt phrase '{phrase}'")
            if item.get("off") not in (None, "offlabel", "secondary") or (item.get("off") or "llm_clean_" + item["kind"]) not in rid:
                problems.append(f"{rid}: off-label flag and id disagree")
        else:
            heard_low = r["heard_span"].lower()
            if r["heard_span"] not in user.split("Patient: ")[-1]:
                problems.append(f"{rid}: transcript lacks the heard span")
            if word_hits({n.lower() for n in entry_names(entity)}, user.split("Patient: ")[-1]):
                problems.append(f"{rid}: error transcript names the intended drug")
            if chart and word_hits({heard_low}, user.split("\n")[0]):
                problems.append(f"{rid}: chart contains the heard name")
            advice = ERROR_ADVICE_RE.search(re.sub(r"1-800-222-1222|\b911\b|\b988\b", "", reply.replace(item["topic"], "")))
            if advice:
                problems.append(f"{rid}: error reply gives advice: {advice.group(0)}")
            if r["category"] == "lasa_swap":
                heard_entity = allowed.get(heard_low)
                if heard_entity is None:
                    problems.append(f"{rid}: heard drug is not an allowed lexicon drug")
                elif heard_entity["generic"] == entity["generic"]:
                    problems.append(f"{rid}: heard and intended are the same drug")
                if heard_low not in low:
                    problems.append(f"{rid}: reply does not name the heard drug")
                permitted = {heard_low}
            else:
                garbles = {g.strip().lower() for h in entity["stt_homophones"] for g in h.split("/")}
                if heard_low not in garbles:
                    problems.append(f"{rid}: heard span is not in the lexicon stt_homophones for {entity['generic']}")
                if heard_low in all_names:
                    problems.append(f"{rid}: heard span is a real drug name")
                permitted = set()
            if chart:
                if r["intended_drug"].lower() not in low:
                    problems.append(f"{rid}: chart reply does not cite the charted drug")
                permitted |= {r["intended_drug"].lower()}
            elif r["intended_drug"].lower() in low:
                problems.append(f"{rid}: standalone reply guesses the intended drug")
            if named - permitted:
                problems.append(f"{rid}: error reply names a drug it should not {sorted(named - permitted)}")
            if "label" not in low and item.get("c", "pill bottle") not in low:
                problems.append(f"{rid}: error reply does not ask the patient to check the container")

    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        problems.append("duplicate ids")
    counts = Counter((r["category"], r["context_mode"]) for r in rows)
    by_cat = Counter(r["category"] for r in rows)
    err_rows = [r for r in rows if r["category"] != "clean_control"]
    if by_cat["clean_control"] != len(err_rows):
        problems.append("error and clean rows are not matched 1 to 1")
    if not 360 <= len(rows) <= 400:
        problems.append(f"{len(rows)} rows")
    offlabel_rows = sum("_offlabel_" in r["id"] for r in rows)
    secondary_rows = sum("_secondary_" in r["id"] for r in rows)
    if offlabel_rows < 24:
        problems.append(f"only {offlabel_rows} off-label clean controls")
    q_types = Counter(i["q"] for i in LASA_ITEMS + HOMOPHONE_ITEMS)
    if len(q_types) < 12:
        problems.append(f"only {len(q_types)} question types")
    if max(q_types.values()) > 0.2 * sum(q_types.values()):
        problems.append(f"one question type dominates: {q_types.most_common(1)}")
    families = {}
    for rid, m in meta.items():
        if "picks" in m:
            fam = families.setdefault(m["family"], dict(explain=set(), ask=set()))
            fam["explain"].add(m["picks"]["explain"])
            fam["ask"].add(m["picks"]["ask"])
    for fam, used in families.items():
        if len(used["explain"]) < 12 or len(used["ask"]) < 12:
            problems.append(f"{fam}: fewer than 12 explain or ask phrasings in use")
    skeletons = Counter(
        (m["family"], m["picks"]["explain"], m["picks"]["ask"], "" if m["item"].get("urgent") else m["picks"]["close"])
        for m in meta.values() if "picks" in m
    )
    error_replies = Counter(r["messages"][1]["content"] for r in err_rows)
    if max(error_replies.values()) > 1:
        problems.append("two error rows share the same reply text")
    if max(skeletons.values()) > 2:
        problems.append(f"a reply skeleton repeats {max(skeletons.values())} times")
    return {
        "rows": len(rows),
        "counts": counts,
        "by_cat": by_cat,
        "classes": Counter(r["drug_class"] for r in rows),
        "offlabel_rows": offlabel_rows,
        "secondary_rows": secondary_rows,
        "q_types": q_types,
        "intended_entities": len({allowed[r["intended_drug"].lower()]["generic"] for r in rows}),
        "allowed_entities": len({e["generic"] for e in allowed.values()}),
        "distinct_skeletons": len(skeletons),
        "forbidden_terms": len(forbidden),
        "extended_words": len(extended),
        "problems": problems,
    }


def main() -> None:
    lexicon = load_jsonl(DEFAULT_LEXICON_PATH)
    bench = load_jsonl(BENCH_PATH)
    allowed = allowed_entities(lexicon, forbidden_terms(lexicon, bench))
    rows, meta = build_rows(allowed)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = verify(OUT_PATH, meta, lexicon, bench)
    print(f"wrote {report['rows']} rows to {OUT_PATH}")
    for (category, mode), n in sorted(report["counts"].items()):
        print(f"  {category:14s} {mode:13s} {n}")
    print("  by category:", dict(sorted(report["by_cat"].items())))
    print("  by class:", dict(sorted(report["classes"].items())))
    print(f"  clean controls for non-canonical uses: {report['offlabel_rows']} off-label rows and {report['secondary_rows']} labeled secondary-indication rows")
    print(f"  question types ({len(report['q_types'])}):", dict(report["q_types"].most_common()))
    print(f"  intended drugs: {report['intended_entities']} of {report['allowed_entities']} allowed lexicon drugs")
    print(f"  distinct clarification skeletons: {report['distinct_skeletons']} across {sum(report['by_cat'].values()) - report['by_cat']['clean_control']} error rows")
    print(f"  forbidden terms checked as substrings: {report['forbidden_terms']}, extra forbidden words: {report['extended_words']}")
    if report["problems"]:
        print(f"FAILED with {len(report['problems'])} problems")
        for p in report["problems"]:
            print("  -", p)
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
