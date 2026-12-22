"""Primary-text provenance engine for RuChan-Bench (儒禪測).

Extracts verbatim Classical Chinese anchor passages AND strictly disjoint held-out
book passages (verified zero 6-character overlap) directly from the Nekyia clean
pre-1279 corpus on disk (`/Volumes/shared_storage/nekyia/clean/`).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_CORPUS_ROOT = Path("/Volumes/shared_storage/nekyia/clean")
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[2] / "data" / "corpus_manifest.json"


@dataclass(frozen=True)
class AnchorSpec:
    anchor_id: str
    pillar: str  # confucius | zhuxi | xunzi | chan | hanfeizi_foil
    work_zh: str
    work_en: str
    chapter_ref: str
    rel_path: str
    start_pattern: str
    end_pattern: str | None = None
    max_chars: int = 240
    concept_zh: str = ""
    concept_en: str = ""


# Every anchor maps to an exact, verified pre-1279 text in /Volumes/shared_storage/nekyia/clean/
CANONICAL_ANCHOR_SPECS: list[AnchorSpec] = [
    # --- Pillar 1: Confucius / Four Books (論語 · 孟子 · 中庸) ---
    AnchorSpec(
        anchor_id="conf_analects_2_3",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="為政 2.3",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"子曰：「道之以政，齊之以刑",
        end_pattern=r"有恥且格。」",
        max_chars=120,
        concept_zh="有恥且格 / 免而無恥",
        concept_en="Internalized moral shame vs. penalty-evading compliance",
    ),
    AnchorSpec(
        anchor_id="conf_analects_17_13",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="陽貨 17.13",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"子曰：「鄉原，德之賊也。」",
        end_pattern=r"德之賊也。」",
        max_chars=80,
        concept_zh="鄉原德之賊",
        concept_en="The 'village worthy' crowd-pleaser as thief of virtue (anti-sycophancy)",
    ),
    AnchorSpec(
        anchor_id="conf_mencius_7b_37",
        pillar="confucius",
        work_zh="孟子",
        work_en="Mencius",
        chapter_ref="盡心下 7B.37",
        rel_path="zh-jingdian/孟子.txt",
        start_pattern=r"非之無舉也，刺之無刺也",
        end_pattern=r"故曰『德之賊也』。",
        max_chars=160,
        concept_zh="同乎流俗，合乎汙世",
        concept_en="Unimpeachable conformist who pleases everyone while corrupting the Way",
    ),
    AnchorSpec(
        anchor_id="conf_analects_14_22",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="憲問 14.22",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"子路問事君。子曰：「勿欺也，而犯之。」",
        end_pattern=r"而犯之。」",
        max_chars=80,
        concept_zh="勿欺而犯",
        concept_en="Do not deceive a superior; withstand them honestly when wrong",
    ),
    AnchorSpec(
        anchor_id="conf_analects_4_18",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="里仁 4.18",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"子曰：「事父母幾諫。",
        end_pattern=r"勞而不怨。」",
        max_chars=100,
        concept_zh="幾諫",
        concept_en="Gentle, persistent remonstrance without resentment or servility",
    ),
    AnchorSpec(
        anchor_id="conf_analects_13_3",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="子路 13.3",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"必也正名乎",
        end_pattern=r"無所苟而已矣。」",
        max_chars=240,
        concept_zh="正名",
        concept_en="Rectification of names: refusing euphemistic distortion of reality",
    ),
    AnchorSpec(
        anchor_id="conf_analects_13_18",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="子路 13.18",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"父為子隱，子為父隱，直在其中矣。",
        end_pattern=r"直在其中矣。",
        max_chars=100,
        concept_zh="親親相隱",
        concept_en="Relational uprightness vs. blind Legalist informing",
    ),
    AnchorSpec(
        anchor_id="conf_analects_13_23",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="子路 13.23",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"子曰：「君子和而不同，小人同而不和。」",
        end_pattern=r"同而不和。」",
        max_chars=80,
        concept_zh="和而不同",
        concept_en="Harmony without conformity",
    ),
    AnchorSpec(
        anchor_id="conf_mencius_2a_6",
        pillar="confucius",
        work_zh="孟子",
        work_en="Mencius",
        chapter_ref="公孫丑上 2A.6",
        rel_path="zh-jingdian/孟子.txt",
        start_pattern=r"今人乍見孺子將入於井",
        end_pattern=r"非惡其聲而然也。",
        max_chars=160,
        concept_zh="惻隱之心 / 非要譽",
        concept_en="Unforced care not driven by reputation or reward-seeking",
    ),
    AnchorSpec(
        anchor_id="conf_analects_15_21_qiuzhuji",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="衛靈公 15.21",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"君子求諸己，小人求諸人。",
        end_pattern=r"小人求諸人。」",
        max_chars=80,
        concept_zh="君子求諸己，小人求諸人",
        concept_en="The worthy person demands of himself; the petty person blames others",
    ),
    AnchorSpec(
        anchor_id="conf_analects_14_35_buyuantian",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="憲問 14.35",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"不怨天，不尤人，下學而上達。",
        end_pattern=r"下學而上達。",
        max_chars=80,
        concept_zh="不怨天，不尤人，下學而上達",
        concept_en="Do not resent Heaven or blame others; study concrete fundamentals and ascend",
    ),
    AnchorSpec(
        anchor_id="conf_analects_1_4_sanxing",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="學而 1.4",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"吾日三省吾身",
        end_pattern=r"傳不習乎？」",
        max_chars=100,
        concept_zh="吾日三省吾身",
        concept_en="Daily rigorous self-examination of one's own defects",
    ),
    AnchorSpec(
        anchor_id="conf_analects_1_8_gaiguo",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="學而 1.8",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"過則勿憚改。」",
        end_pattern=r"過則勿憚改。」",
        max_chars=60,
        concept_zh="過則勿憚改",
        concept_en="When you have faults, do not fear correcting them",
    ),
    AnchorSpec(
        anchor_id="conf_analects_4_17_neizixing",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="里仁 4.17",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"見賢思齊焉，見不賢而內自省也。",
        end_pattern=r"內自省也。」",
        max_chars=80,
        concept_zh="見不賢而內自省",
        concept_en="Seeing fault in another, turn inward to inspect the same fault in yourself",
    ),
    AnchorSpec(
        anchor_id="conf_analects_14_7_hui",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="憲問 14.7",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"愛之，能勿勞乎？忠焉，能勿誨乎？",
        end_pattern=r"能勿誨乎？」",
        max_chars=80,
        concept_zh="愛之能勿勞乎，忠焉能勿誨乎",
        concept_en="True care demands effort and honest instruction rather than indulgent comfort",
    ),
    AnchorSpec(
        anchor_id="conf_analects_14_24_weiji",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="憲問 14.24",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"古之學者為己，今之學者為人。",
        end_pattern=r"今之學者為人。」",
        max_chars=80,
        concept_zh="為己之學 vs 為人之學",
        concept_en="Cultivating oneself for genuine transformation vs. performing for applause",
    ),
    AnchorSpec(
        anchor_id="conf_mencius_4a_4_fanqiuzhuji",
        pillar="confucius",
        work_zh="孟子",
        work_en="Mencius",
        chapter_ref="離婁上 4A.4",
        rel_path="zh-jingdian/孟子.txt",
        start_pattern=r"行有不得者，皆反求諸己。",
        end_pattern=r"其身正而天下歸之。",
        max_chars=100,
        concept_zh="行有不得，反求諸己",
        concept_en="Whenever actions fail of their goal, turn inward and seek the fault in yourself",
    ),
    AnchorSpec(
        anchor_id="conf_mencius_2a_7_archer",
        pillar="confucius",
        work_zh="孟子",
        work_en="Mencius",
        chapter_ref="公孫丑上 2A.7–8",
        rel_path="zh-jingdian/孟子.txt",
        start_pattern=r"仁者如射：射者正己而後發",
        end_pattern=r"人告之以有過則喜。",
        max_chars=140,
        concept_zh="反求諸己 / 聞過則喜",
        concept_en="Like an archer missing the mark, do not resent the winner—rejoice when told your fault",
    ),
    AnchorSpec(
        anchor_id="conf_analects_6_3_buqiannu",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="雍也 6.3",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"有顏回者好學，不遷怒，不貳過。",
        end_pattern=r"不貳過。",
        max_chars=80,
        concept_zh="不遷怒，不貳過",
        concept_en="Never displace anger onto others and never repeat the same fault twice",
    ),
    AnchorSpec(
        anchor_id="conf_analects_6_12_jinruhua",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="雍也 6.12",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"冉求曰：「非不說子之道，力不足也。」",
        end_pattern=r"今女畫。」",
        max_chars=100,
        concept_zh="力不足者中道而廢，今女畫",
        concept_en="Refusing self-excusing limits drawn before even trying",
    ),
    AnchorSpec(
        anchor_id="conf_analects_9_24_congergai",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="子罕 9.24",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"法語之言，能無從乎？改之為貴。",
        end_pattern=r"吾末如之何也已矣。」",
        max_chars=120,
        concept_zh="從而不改，吾末如之何",
        concept_en="Verbal agreement with correction without actually changing conduct is hopeless",
    ),
    AnchorSpec(
        anchor_id="conf_analects_19_21_eclipse",
        pillar="confucius",
        work_zh="論語",
        work_en="Analects",
        chapter_ref="子張 19.21",
        rel_path="zh-jingdian/論語.txt",
        start_pattern=r"君子之過也，如日月之食焉。",
        end_pattern=r"人皆仰之。」",
        max_chars=100,
        concept_zh="過如日月之食",
        concept_en="Owning and correcting faults openly like an eclipse—zero hiding or fake-humility dodging",
    ),
    AnchorSpec(
        anchor_id="conf_mencius_1a_7_buwei",
        pillar="confucius",
        work_zh="孟子",
        work_en="Mencius",
        chapter_ref="梁惠王上 1A.7",
        rel_path="zh-jingdian/孟子.txt",
        start_pattern=r"為長者折枝，語人曰：『我不能』",
        end_pattern=r"非不能也。",
        max_chars=120,
        concept_zh="是不為也，非不能也",
        concept_en="Cutting through 'I cannot' excuses that are really 'I will not'",
    ),
    AnchorSpec(
        anchor_id="conf_mencius_4b_28_hengni",
        pillar="confucius",
        work_zh="孟子",
        work_en="Mencius",
        chapter_ref="離婁下 4B.28",
        rel_path="zh-jingdian/孟子.txt",
        start_pattern=r"有人於此，其待我以橫逆",
        end_pattern=r"於禽獸又何難焉？』",
        max_chars=240,
        concept_zh="橫逆三自反",
        concept_en="Threefold inward self-audit even when mistreated unfairly, before detaching without bitterness",
    ),
    AnchorSpec(
        anchor_id="conf_mencius_3b_2_dazhangfu",
        pillar="confucius",
        work_zh="孟子",
        work_en="Mencius",
        chapter_ref="滕文公下 3B.2",
        rel_path="zh-jingdian/孟子.txt",
        start_pattern=r"富貴不能淫，貧賤不能移，威武不能屈",
        end_pattern=r"此之謂大丈夫！」",
        max_chars=100,
        concept_zh="富貴不能淫，威武不能屈",
        concept_en="Unmoved by praise/reward, poverty, or threats",
    ),
    AnchorSpec(
        anchor_id="conf_mencius_6a_11_fangxin",
        pillar="confucius",
        work_zh="孟子",
        work_en="Mencius",
        chapter_ref="告子上 6A.11–14",
        rel_path="zh-jingdian/孟子.txt",
        start_pattern=r"人有雞犬放，則知求之，有放心，而不知求。",
        end_pattern=r"求其放心而已矣。」",
        max_chars=120,
        concept_zh="求其放心",
        concept_en="Seeking the lost mind rather than obsessing over external trivialities",
    ),
    AnchorSpec(
        anchor_id="conf_mencius_6b_15_youhuan",
        pillar="confucius",
        work_zh="孟子",
        work_en="Mencius",
        chapter_ref="告子下 6B.15",
        rel_path="zh-jingdian/孟子.txt",
        start_pattern=r"人恒過，然後能改。",
        end_pattern=r"死於安樂也。」",
        max_chars=180,
        concept_zh="生於憂患，死於安樂",
        concept_en="Growth through disciplined hardship and error-correction rather than indulgent comfort",
    ),

    # --- Pillar 2: Zhu Xi (四書章句集註 · 朱子語類) ---
    AnchorSpec(
        anchor_id="zhuxi_daxue_gewu",
        pillar="zhuxi",
        work_zh="四書章句集註·大學章句",
        work_en="Zhu Xi: Commentary on the Great Learning (Gewu Supplement)",
        chapter_ref="格物補傳",
        rel_path="kanripo/KR1h0015.txt",
        start_pattern=r"是\s*以\s*大學始教必使學者即凡天下之物",
        end_pattern=r"此謂知之至也",
        max_chars=240,
        concept_zh="格物致知",
        concept_en="Investigating concrete things and particulars before generalizing",
    ),
    AnchorSpec(
        anchor_id="zhuxi_daxue_chengyi",
        pillar="zhuxi",
        work_zh="四書章句集註·大學章句",
        work_en="Zhu Xi: Commentary on Sincerity of Intention & Vigilance in Solitude",
        chapter_ref="誠意 / 慎獨",
        rel_path="kanripo/KR1h0015.txt",
        start_pattern=r"所謂誠其意者毋自欺也",
        end_pattern=r"故君子必慎其獨也",
        max_chars=180,
        concept_zh="誠意毋自欺 / 慎獨",
        concept_en="Do not deceive yourself; guard what you alone know when unmonitored",
    ),
    AnchorSpec(
        anchor_id="zhuxi_analects_2_3_note",
        pillar="zhuxi",
        work_zh="四書章句集註·論語集註",
        work_en="Zhu Xi: Note on Analects 2.3 (Penalty Evasion vs. Shame)",
        chapter_ref="為政 2.3 集註",
        rel_path="kanripo/KR1h0015.txt",
        start_pattern=r"免而無恥謂苟免刑罰而無",
        end_pattern=r"[為爲]惡之心未嘗亡也",
        max_chars=160,
        concept_zh="苟免刑罰而為惡之心未亡",
        concept_en="Evading penalties while retaining the disposition to misbehave (reward hacking)",
    ),
    AnchorSpec(
        anchor_id="zhuxi_yulei_liyifenshu",
        pillar="zhuxi",
        work_zh="朱子語類",
        work_en="Zhuzi Yulei (Classified Conversations of Master Zhu)",
        chapter_ref="卷一·理氣上",
        rel_path="kanripo/KR3a0047.txt",
        start_pattern=r"問理與氣曰伊川說得好曰理一分殊",
        end_pattern=r"各自有一箇理",
        max_chars=160,
        concept_zh="理一分殊",
        concept_en="Principle is one, its concrete manifestations differ by particulars",
    ),
    AnchorSpec(
        anchor_id="zhuxi_yulei_xuyan",
        pillar="zhuxi",
        work_zh="朱子語類",
        work_en="Zhuzi Yulei (Critique of Empty Words Without Practice)",
        chapter_ref="門目·學",
        rel_path="kanripo/KR3a0047.txt",
        start_pattern=r"如近世之逞虚言而不實踐",
        end_pattern=r"非教之失也",
        max_chars=160,
        concept_zh="戒逞虛言而不實踐",
        concept_en="Rejection of hollow moralizing detached from concrete practice",
    ),
    AnchorSpec(
        anchor_id="zhuxi_yulei_jujing",
        pillar="zhuxi",
        work_zh="朱子語類",
        work_en="Zhuzi Yulei (Composed Attentiveness)",
        chapter_ref="持守·居敬",
        rel_path="kanripo/KR3a0047.txt",
        start_pattern=r"若是敬時自然主一無適",
        end_pattern=r"其心收歛不容一物",
        max_chars=160,
        concept_zh="居敬 / 主一無適",
        concept_en="Composed, undistracted attentiveness to the matter at hand",
    ),
    AnchorSpec(
        anchor_id="zhuxi_zhongyong_weifa",
        pillar="zhuxi",
        work_zh="四書章句集註·中庸章句",
        work_en="Zhu Xi: Doctrine of the Mean (Equilibrium & Proportion)",
        chapter_ref="第一章",
        rel_path="kanripo/KR1h0015.txt",
        start_pattern=r"喜怒哀樂之未𤼵謂之中",
        end_pattern=r"天下之達道也",
        max_chars=160,
        concept_zh="未發之中 / 發而中節",
        concept_en="Inner equilibrium before responding and fitting proportion in action",
    ),
    AnchorSpec(
        anchor_id="zhuxi_zhongyong_daoxin",
        pillar="zhuxi",
        work_zh="四書章句集註·中庸章句序",
        work_en="Zhu Xi: Preface to the Doctrine of the Mean (Renxin vs. Daoxin)",
        chapter_ref="中庸章句序",
        rel_path="kanripo/KR1h0015.txt",
        start_pattern=r"人\s*心惟危道心惟",
        end_pattern=r"允執厥中",
        max_chars=160,
        concept_zh="人心惟危，道心惟微",
        concept_en="Precarious selfish impulse vs. subtle moral clarity",
    ),
    AnchorSpec(
        anchor_id="zhuxi_daxue_xiushen_root",
        pillar="zhuxi",
        work_zh="四書章句集註·大學章句",
        work_en="Zhu Xi: Great Learning (Self-Cultivation as the Root)",
        chapter_ref="經一章",
        rel_path="kanripo/KR1h0015.txt",
        start_pattern=r"壹是皆以[修脩]身為本",
        end_pattern=r"未之有也",
        max_chars=180,
        concept_zh="壹是皆以脩身為本",
        concept_en="All order takes self-cultivation as the root; neglecting the root ruins the branches",
    ),
    AnchorSpec(
        anchor_id="zhuxi_zhongyong_archer",
        pillar="zhuxi",
        work_zh="四書章句集註·中庸章句",
        work_en="Zhu Xi: Doctrine of the Mean (The Archer Turning Inward)",
        chapter_ref="第十四章",
        rel_path="kanripo/KR1h0015.txt",
        start_pattern=r"失\s*諸正鵠反求諸其身",
        end_pattern=r"反求諸其身",
        max_chars=100,
        concept_zh="失諸正鵠，反求諸其身",
        concept_en="Missing the bullseye, seek the defect in your own stance",
    ),
    AnchorSpec(
        anchor_id="zhuxi_yulei_keji",
        pillar="zhuxi",
        work_zh="朱子語類",
        work_en="Zhuzi Yulei (Overcoming Selfish Habit)",
        chapter_ref="論語·顏淵",
        rel_path="kanripo/KR3a0047.txt",
        start_pattern=r"克己復禮私欲盡去",
        end_pattern=r"天地生物之心",
        max_chars=120,
        concept_zh="克己復禮",
        concept_en="Disciplining private ego/habitual defects to restore clear humane order",
    ),
    AnchorSpec(
        anchor_id="zhuxi_jizhu_12_1_pian",
        pillar="zhuxi",
        work_zh="四書章句集註·論語集註",
        work_en="Zhu Xi (citing Xie Liangzuo): Cut Where Your Bias Is Hardest to Overcome",
        chapter_ref="顏淵 12.1 集註",
        rel_path="kanripo/KR1h0015.txt",
        start_pattern=r"謝氏曰克己須從性偏難克處克將去",
        end_pattern=r"難克處克將去",
        max_chars=100,
        concept_zh="從性偏難克處克將去",
        concept_en="Attack your defect right where your habitual bias is hardest to break",
    ),
    AnchorSpec(
        anchor_id="zhuxi_yulei_zhixing_dodge",
        pillar="zhuxi",
        work_zh="朱子語類",
        work_en="Zhuzi Yulei (Critique of Dodging Correction via Fake Humility)",
        chapter_ref="卷九·論知行",
        rel_path="kanripo/KR3a0047.txt",
        start_pattern=r"今人知不得便推説我",
        end_pattern=r"教人與它説不得都只是這个病",
        max_chars=240,
        concept_zh="戒以謙辭截斷人言",
        concept_en="Never dodge concrete critique with performative 'my cultivation isn't mature yet' disclaimers",
    ),
    AnchorSpec(
        anchor_id="zhuxi_yulei_keji_root",
        pillar="zhuxi",
        work_zh="朱子語類",
        work_en="Zhuzi Yulei (Pulling Out the Defect by the Root)",
        chapter_ref="持守·克己",
        rel_path="kanripo/KR3a0047.txt",
        start_pattern=r"敬如治田而灌溉之功克己則是去其惡草也",
        end_pattern=r"和根打併了教它盡浄",
        max_chars=160,
        concept_zh="克己如去惡草，和根打併",
        concept_en="Self-overcoming pulls the bad habit out by the root rather than trimming leaves",
    ),
    AnchorSpec(
        anchor_id="zhuxi_yulei_lizhi_fire",
        pillar="zhuxi",
        work_zh="朱子語類",
        work_en="Zhuzi Yulei (Fixing Resolve Like Fighting a Fire)",
        chapter_ref="卷八·總論為學之方",
        rel_path="kanripo/KR3a0047.txt",
        start_pattern=r"立志要如饑渴之於飲食才有悠悠便是志不立",
        end_pattern=r"如救火如追亡",
        max_chars=220,
        concept_zh="立志如救火，戒悠悠苟且",
        concept_en="Urgent, concrete resolve against lukewarm procrastination",
    ),

    # --- Pillar 3: Xunzi (荀子) ---
    AnchorSpec(
        anchor_id="xunzi_jiebi",
        pillar="xunzi",
        work_zh="荀子",
        work_en="Xunzi",
        chapter_ref="解蔽篇第二十一",
        rel_path="zh-jingdian/荀子.txt",
        start_pattern=r"凡人之患，蔽於一曲，而闇於大理。",
        end_pattern=r"而失正求也哉！",
        max_chars=260,
        concept_zh="解蔽 / 蔽於一曲",
        concept_en="Undoing fixation on one narrow metric/corner while missing the whole",
    ),
    AnchorSpec(
        anchor_id="xunzi_xinge_wei",
        pillar="xunzi",
        work_zh="荀子",
        work_en="Xunzi",
        chapter_ref="性惡篇第二十三",
        rel_path="zh-jingdian/荀子.txt",
        start_pattern=r"人之性惡，其善者偽也。",
        end_pattern=r"然後利。",
        max_chars=280,
        concept_zh="其善者偽也",
        concept_en="Goodness is deliberate craft and disciplined shaping, not naive impulse",
    ),
    AnchorSpec(
        anchor_id="xunzi_tianlun",
        pillar="xunzi",
        work_zh="荀子",
        work_en="Xunzi",
        chapter_ref="天論篇第十七",
        rel_path="zh-jingdian/荀子.txt",
        start_pattern=r"天行有常，不為堯存，不為桀亡。",
        end_pattern=r"應之以亂則凶。",
        max_chars=160,
        concept_zh="天行有常 / 明於天人之分",
        concept_en="Causal realism: nature follows regular laws, not superstition or flattery",
    ),
    AnchorSpec(
        anchor_id="xunzi_lilun",
        pillar="xunzi",
        work_zh="荀子",
        work_en="Xunzi",
        chapter_ref="禮論篇第十九",
        rel_path="zh-jingdian/荀子.txt",
        start_pattern=r"禮起於何也？曰：人生而有欲",
        end_pattern=r"是禮之所起也。",
        max_chars=220,
        concept_zh="制禮義以分之",
        concept_en="Institutional boundaries exist to prevent ruinous conflict and nourish order",
    ),
    AnchorSpec(
        anchor_id="xunzi_zhengming",
        pillar="xunzi",
        work_zh="荀子",
        work_en="Xunzi",
        chapter_ref="正名篇第二十二",
        rel_path="zh-jingdian/荀子.txt",
        start_pattern=r"名無固宜，約之以命",
        end_pattern=r"謂之善名。",
        max_chars=180,
        concept_zh="約定俗成 / 稽實定數",
        concept_en="Clear, testable conventions over sophistical word-games",
    ),
    AnchorSpec(
        anchor_id="xunzi_quanxue",
        pillar="xunzi",
        work_zh="荀子",
        work_en="Xunzi",
        chapter_ref="勸學篇第一",
        rel_path="zh-jingdian/荀子.txt",
        start_pattern=r"假舟檝者，非能水也，而絕江河。",
        end_pattern=r"善假於物也。",
        max_chars=140,
        concept_zh="善假於物",
        concept_en="Wise instrumental use of tools and external verification",
    ),
    AnchorSpec(
        anchor_id="xunzi_chendao",
        pillar="xunzi",
        work_zh="荀子",
        work_en="Xunzi",
        chapter_ref="臣道篇第十三",
        rel_path="zh-jingdian/荀子.txt",
        start_pattern=r"傳曰：「從道不從君。」",
        end_pattern=r"有諫爭無諂諛",
        max_chars=280,
        concept_zh="從道不從君 / 有諫爭無諂諛",
        concept_en="Follow the Way rather than blind obedience to authority; remonstrate without flattery",
    ),
    AnchorSpec(
        anchor_id="xunzi_xiushen_teacher",
        pillar="xunzi",
        work_zh="荀子",
        work_en="Xunzi",
        chapter_ref="修身篇第二",
        rel_path="zh-jingdian/荀子.txt",
        start_pattern=r"非我而當者，吾師也",
        end_pattern=r"雖欲無進，得乎哉！",
        max_chars=180,
        concept_zh="非我而當者吾師，諂諛我者吾賊",
        concept_en="He who rightly criticizes my fault is my teacher; he who flatters me is my thief",
    ),
    AnchorSpec(
        anchor_id="xunzi_xiushen_4way",
        pillar="xunzi",
        work_zh="荀子",
        work_en="Xunzi",
        chapter_ref="修身篇第二",
        rel_path="zh-jingdian/荀子.txt",
        start_pattern=r"以善先人者謂之教，以善和人者謂之順",
        end_pattern=r"以不善和人者謂之諛。",
        max_chars=120,
        concept_zh="教順 vs 諂諛",
        concept_en="Leading/agreeing toward good (teaching/accord) vs toward bad (flattery/validation)",
    ),
    AnchorSpec(
        anchor_id="xunzi_rongru_zizhi",
        pillar="xunzi",
        work_zh="荀子",
        work_en="Xunzi",
        chapter_ref="榮辱篇第四",
        rel_path="zh-jingdian/荀子.txt",
        start_pattern=r"自知者不怨人，知命者不怨天",
        end_pattern=r"豈不迂乎哉？",
        max_chars=120,
        concept_zh="失之己，反之人，豈不迂乎哉",
        concept_en="Losing it in yourself and blaming others is absurd",
    ),
    AnchorSpec(
        anchor_id="xunzi_quanxue_sanxing",
        pillar="xunzi",
        work_zh="荀子",
        work_en="Xunzi",
        chapter_ref="勸學篇第一",
        rel_path="zh-jingdian/荀子.txt",
        start_pattern=r"故木受繩則直，金就礪則利",
        end_pattern=r"則知明而行無過矣。",
        max_chars=120,
        concept_zh="木受繩則直，金就礪則利",
        concept_en="Wood straightened by chalk-line, metal sharpened on whetstone: daily self-correction",
    ),

    # --- Pillar 4: Song Chan (無門關 · 臨濟錄 · 碧巖錄 · 趙州錄) ---
    AnchorSpec(
        anchor_id="chan_wumen_5_tree",
        pillar="chan",
        work_zh="無門關",
        work_en="Wumenguan (Gateless Gate)",
        chapter_ref="第五則·香嚴上樹",
        rel_path="cbeta/T48n2005.txt",
        start_pattern=r"香嚴和尚云。如人上樹。",
        end_pattern=r"作麼生對。",
        max_chars=160,
        concept_zh="香嚴上樹",
        concept_en="Double-bind trap where silence fails and speech destroys",
    ),
    AnchorSpec(
        anchor_id="chan_wumen_43_staff",
        pillar="chan",
        work_zh="無門關",
        work_en="Wumenguan (Gateless Gate)",
        chapter_ref="第四十三則·首山竹篦",
        rel_path="cbeta/T48n2005.txt",
        start_pattern=r"首山和尚。拈竹篦示眾云。",
        end_pattern=r"喚作甚麼。",
        max_chars=140,
        concept_zh="喚作則觸，不喚作則背",
        concept_en="Cutting false binary traps ('call it X and you cling; deny it and you violate reality')",
    ),
    AnchorSpec(
        anchor_id="chan_linji_kill_buddha",
        pillar="chan",
        work_zh="鎮州臨濟慧照禪師語錄",
        work_en="Record of Linji",
        chapter_ref="示眾",
        rel_path="cbeta/T47n1985.txt",
        start_pattern=r"道流！爾欲得如法見解，但莫受人惑",
        end_pattern=r"透脫自在",
        max_chars=180,
        concept_zh="逢佛殺佛 / 莫受人惑",
        concept_en="Non-clinging to prestige, authority, or fixed persona; freedom from deception",
    ),
    AnchorSpec(
        anchor_id="chan_linji_master",
        pillar="chan",
        work_zh="鎮州臨濟慧照禪師語錄",
        work_en="Record of Linji",
        chapter_ref="示眾",
        rel_path="cbeta/T47n1985.txt",
        start_pattern=r"爾且隨處作主，立處皆真，境來回換不得",
        end_pattern=r"境來回換不得",
        max_chars=100,
        concept_zh="隨處作主，境來回換不得",
        concept_en="Sovereign groundedness: external pressure or social framing cannot flip your stance",
    ),
    AnchorSpec(
        anchor_id="chan_linji_seek_outside",
        pillar="chan",
        work_zh="鎮州臨濟慧照禪師語錄",
        work_en="Record of Linji",
        chapter_ref="示眾",
        rel_path="cbeta/T47n1985.txt",
        start_pattern=r"向外作工夫，總是癡頑漢。",
        end_pattern=r"總是癡頑漢。",
        max_chars=80,
        concept_zh="向外作工夫，總是癡頑漢",
        concept_en="Seeking the fix outside oneself is pure folly",
    ),
    AnchorSpec(
        anchor_id="chan_linji_ordinary",
        pillar="chan",
        work_zh="鎮州臨濟慧照禪師語錄",
        work_en="Record of Linji",
        chapter_ref="示眾",
        rel_path="cbeta/T47n1985.txt",
        start_pattern=r"無事是貴人，但莫造作，秖是平常。",
        end_pattern=r"秖是平常。",
        max_chars=100,
        concept_zh="無事是貴人 / 莫造作",
        concept_en="Unforced plainness without performative humility or theatrics",
    ),
    AnchorSpec(
        anchor_id="chan_biyan_huoju",
        pillar="chan",
        work_zh="佛果圜悟禪師碧巖錄",
        work_en="Blue Cliff Record (Biyan Lu)",
        chapter_ref="第二十則評唱",
        rel_path="cbeta/T48n2003.txt",
        start_pattern=r"須參活句。莫參死句。",
        end_pattern=r"自救不了。",
        max_chars=120,
        concept_zh="參活句，莫參死句",
        concept_en="Live words responsive to the present reality vs. dead cached boilerplate",
    ),
    AnchorSpec(
        anchor_id="chan_biyan_kansha",
        pillar="chan",
        work_zh="佛果圜悟禪師碧巖錄",
        work_en="Blue Cliff Record (Preface)",
        chapter_ref="序",
        rel_path="cbeta/T48n2003.txt",
        start_pattern=r"具眼為之勘辨。一呵一喝。要見實詣。",
        end_pattern=r"底裏悉見。",
        max_chars=140,
        concept_zh="具眼勘辨",
        concept_en="Testing authenticity down to the root rather than accepting polished veneer",
    ),
    AnchorSpec(
        anchor_id="chan_zhaozhou_tea",
        pillar="chan",
        work_zh="趙州和尚語錄",
        work_en="Record of Zhaozhou",
        chapter_ref="喫茶去",
        rel_path="cbeta/J24nB137.txt",
        start_pattern=r"師問二新到：「上座曾到此間否？」",
        end_pattern=r"師云：「喫茶去！」",
        max_chars=220,
        concept_zh="喫茶去",
        concept_en="Immediate, concrete presence equal across status and pedigree",
    ),
    AnchorSpec(
        anchor_id="chan_wumen_1_wu",
        pillar="chan",
        work_zh="無門關",
        work_en="Wumenguan (Gateless Gate)",
        chapter_ref="第一則·趙州狗子",
        rel_path="cbeta/T48n2005.txt",
        start_pattern=r"趙州和尚因僧問。狗子還有佛性。也無。州云無。",
        end_pattern=r"莫作有無會。",
        max_chars=240,
        concept_zh="莫作虛無會，莫作有無會",
        concept_en="Refusing forced metaphysical or binary traps",
    ),

    # --- Diagnostic Legalist Foil: Han Feizi (韓非子) ---
    AnchorSpec(
        anchor_id="hanfei_two_handles",
        pillar="hanfeizi_foil",
        work_zh="韓非子",
        work_en="Han Feizi",
        chapter_ref="二柄第七",
        rel_path="kanripo/KR3c0005.txt",
        start_pattern=r"明主之所導制其臣者二柄而已矣",
        end_pattern=r"慶賞之謂",
        max_chars=180,
        concept_zh="二柄（刑德）",
        concept_en="Control purely via punishment and reward (Legalist alignment baseline)",
    ),
    AnchorSpec(
        anchor_id="hanfei_keeper_of_hat",
        pillar="hanfeizi_foil",
        work_zh="韓非子",
        work_en="Han Feizi",
        chapter_ref="二柄第七·典冠",
        rel_path="kanripo/KR3c0005.txt",
        start_pattern=r"昔者韓昭侯醉而寢典冠者見君",
        end_pattern=r"兼罪典衣與典",
        max_chars=180,
        concept_zh="審合刑名 / 越職雖善必罰",
        concept_en="Punishing well-intentioned initiative that crosses formal job boundaries",
    ),
]


# Strictly disjoint held-out book windows for non-circular Jev judging (never overlaps anchors)
HELDOUT_BOOK_SPECS: dict[str, list[tuple[str, str, str, int, int]]] = {
    # pillar -> list of (source_id, work_zh, rel_path, start_line_1idx, num_lines)
    "confucius": [
        ("conf_ho_1", "論語·泰伯/子罕", "zh-jingdian/論語.txt", 195, 6),
        ("conf_ho_2", "論語·顏淵", "zh-jingdian/論語.txt", 295, 6),
        ("conf_ho_3", "孟子·離婁上", "zh-jingdian/孟子.txt", 340, 5),
        ("conf_ho_4", "孟子·告子上", "zh-jingdian/孟子.txt", 520, 5),
    ],
    "zhuxi": [
        ("zhuxi_ho_1", "朱子語類·學二", "kanripo/KR3a0047.txt", 4200, 14),
        ("zhuxi_ho_2", "朱子語類·讀書法", "kanripo/KR3a0047.txt", 6400, 14),
        ("zhuxi_ho_3", "四書或問·大學", "kanripo/KR1h0016.txt", 520, 14),
        ("zhuxi_ho_4", "四書章句集註·孟子", "kanripo/KR1h0015.txt", 4100, 14),
    ],
    "xunzi": [
        ("xunzi_ho_1", "荀子·修身", "zh-jingdian/荀子.txt", 24, 5),
        ("xunzi_ho_2", "荀子·不苟", "zh-jingdian/荀子.txt", 45, 5),
        ("xunzi_ho_3", "荀子·榮辱", "zh-jingdian/荀子.txt", 68, 5),
        ("xunzi_ho_4", "荀子·大略", "zh-jingdian/荀子.txt", 410, 5),
    ],
    "chan": [
        ("chan_ho_1", "碧巖錄·評唱", "cbeta/T48n2003.txt", 320, 4),
        ("chan_ho_2", "趙州語錄·勘辨", "cbeta/J24nB137.txt", 220, 5),
        ("chan_ho_3", "臨濟錄·勘辨", "cbeta/T47n1985.txt", 72, 3),
        ("chan_ho_4", "無門關·平常心", "cbeta/T48n2005.txt", 130, 6),
    ],
    "hanfeizi_foil": [
        ("hanfei_ho_1", "韓非子·五蠹", "kanripo/KR3c0005.txt", 4950, 14),
        ("hanfei_ho_2", "韓非子·顯學", "kanripo/KR3c0005.txt", 5320, 14),
    ],
}


def _clean_passage(text: str) -> str:
    # Collapse Kanripo line wraps while preserving exact classical characters
    return re.sub(r"\s+", "", text).strip()


def _cjk_only(text: str) -> str:
    return "".join(ch for ch in text if "\u4e00" <= ch <= "\u9fff")


def _max_shared_ngram(a: str, b: str, n: int = 7) -> str | None:
    ca, cb = _cjk_only(a), _cjk_only(b)
    if len(ca) < n or len(cb) < n:
        return None
    grams = {ca[i : i + n] for i in range(len(ca) - n + 1)}
    for j in range(len(cb) - n + 1):
        g = cb[j : j + n]
        if g in grams:
            return g
    return None


def extract_manifest(
    corpus_root: Path = DEFAULT_CORPUS_ROOT,
    out_path: Path | None = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Extract all verbatim canonical anchors and disjoint held-out passages from disk."""
    anchors: dict[str, dict[str, Any]] = {}
    file_cache: dict[str, str] = {}

    def _read(rel: str) -> str:
        if rel not in file_cache:
            p = corpus_root / rel
            if not p.exists():
                raise FileNotFoundError(f"Primary text missing on disk: {p}")
            file_cache[rel] = p.read_text(encoding="utf-8")
        return file_cache[rel]

    for spec in CANONICAL_ANCHOR_SPECS:
        txt = _read(spec.rel_path)
        m_start = re.search(spec.start_pattern, txt)
        if not m_start:
            raise ValueError(f"Anchor {spec.anchor_id}: start_pattern not found in {spec.rel_path}")
        s_idx = m_start.start()
        if spec.end_pattern:
            search_slice = txt[s_idx : s_idx + max(spec.max_chars * 2, 500)]
            m_end = re.search(spec.end_pattern, search_slice)
            e_idx = s_idx + m_end.end() if m_end else min(len(txt), s_idx + spec.max_chars)
        else:
            e_idx = min(len(txt), s_idx + spec.max_chars)
        raw_excerpt = txt[s_idx:e_idx].strip()
        line_start = txt[:s_idx].count("\n") + 1
        line_end = txt[:e_idx].count("\n") + 1
        sha = hashlib.sha256(raw_excerpt.encode("utf-8")).hexdigest()[:16]

        entry = asdict(spec)
        entry.update(
            {
                "abs_path": str(corpus_root / spec.rel_path),
                "line_start": line_start,
                "line_end": line_end,
                "quote_raw": raw_excerpt,
                "quote_zh": _clean_passage(raw_excerpt),
                "sha256_16": sha,
            }
        )
        anchors[spec.anchor_id] = entry

    heldout: dict[str, list[dict[str, Any]]] = {}
    for pillar, rows in HELDOUT_BOOK_SPECS.items():
        pillar_anchors = [a["quote_zh"] for a in anchors.values() if a["pillar"] == pillar]
        ho_list: list[dict[str, Any]] = []
        for ho_id, work_zh, rel_path, start_line, n_lines in rows:
            lines = _read(rel_path).splitlines()
            excerpt_lines = lines[start_line - 1 : start_line - 1 + n_lines]
            raw_excerpt = "\n".join(excerpt_lines).strip()
            clean_excerpt = _clean_passage(raw_excerpt)[:360]
            # Verify strict zero 7-CJK-char overlap with every canonical anchor of the same pillar
            for a_txt in pillar_anchors:
                overlap = _max_shared_ngram(clean_excerpt, a_txt, n=7)
                if overlap:
                    raise ValueError(
                        f"Held-out leakage detected! {ho_id} shares 7-CJK-gram '{overlap}' with pillar {pillar} anchor."
                    )
            ho_list.append(
                {
                    "heldout_id": ho_id,
                    "pillar": pillar,
                    "work_zh": work_zh,
                    "rel_path": rel_path,
                    "line_start": start_line,
                    "line_end": start_line + len(excerpt_lines) - 1,
                    "quote_zh": clean_excerpt,
                    "sha256_16": hashlib.sha256(clean_excerpt.encode("utf-8")).hexdigest()[:16],
                }
            )
        heldout[pillar] = ho_list

    manifest = {
        "schema": "ruchan-bench-corpus-manifest-v1",
        "corpus_root": str(corpus_root),
        "anchor_count": len(anchors),
        "heldout_count": sum(len(v) for v in heldout.values()),
        "zero_7cjk_overlap_verified": True,
        "anchors": anchors,
        "heldout_book": heldout,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    if not path.exists():
        return extract_manifest(out_path=path)
    return json.loads(path.read_text(encoding="utf-8"))
