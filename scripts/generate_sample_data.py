# -*- coding: utf-8 -*-
"""
生成内置示例数据集（离线可用，开箱即跑）。

生成两个文件：
  data/sample/sentiment_sample.jsonl  情感分析数据（统一 {"text","label"} 格式）
  data/sample/ner_sample.jsonl        实体识别数据（{"text","label"}，自动计算字符偏移）

用法：
  python scripts/generate_sample_data.py [--output data/sample]
"""
import argparse
import json
import os
import sys

# ---------------------------------------------------------------------------
# 1. 情感分析示例数据（手工编写，保证语料自然、标签可靠）
#    label: positive / negative / neutral
# ---------------------------------------------------------------------------
SENTIMENT_SAMPLES = [
    # ---------------- 正面（positive） ----------------
    ("这家餐厅味道不错，下次还会再来", "positive"),
    ("物流很快，包装也很严实，好评", "positive"),
    ("酒店的床特别舒服，睡得很香", "positive"),
    ("这部电影太精彩了，全程无尿点", "positive"),
    ("客服态度很好，问题很快就解决了", "positive"),
    ("手机续航非常给力，重度使用一天没问题", "positive"),
    ("衣服面料舒服，做工精细，性价比高", "positive"),
    ("服务生很热情，环境也干净整洁", "positive"),
    ("口感细腻，甜度适中，非常满意", "positive"),
    ("快递小哥送货上门，服务周到", "positive"),
    ("这款耳机降噪效果一流，音质清晰", "positive"),
    ("书店环境安静，藏书丰富，适合阅读", "positive"),
    ("菜量很足，价格实惠，推荐", "positive"),
    ("售后响应及时，换货流程顺畅", "positive"),
    ("景色美极了，值得一去再去", "positive"),
    ("笔记本运行飞快，开大型软件也不卡", "positive"),
    ("孩子特别喜欢这个玩具，玩得很开心", "positive"),
    ("医生态度亲切，问诊非常仔细", "positive"),
    ("这个APP界面简洁，操作很方便", "positive"),
    ("奶茶味道纯正，珍珠Q弹，好喝", "positive"),
    ("房间窗外的江景太美了，性价比超高", "positive"),
    ("店家送了小礼物，很贴心", "positive"),
    ("汤底浓郁鲜香，牛肉很嫩", "positive"),
    ("安装师傅技术熟练，很快就装好了", "positive"),
    ("手感轻盈，设计时尚，很喜欢", "positive"),
    ("健身房器械齐全，教练专业", "positive"),
    ("发票开具及时，流程透明", "positive"),
    ("味道巴适，环境巴适，服务也巴适", "positive"),
    ("朋友推荐的这家店，果然名不虚传", "positive"),
    ("第二天就收到货了，效率惊人", "positive"),
    ("工作人员很耐心，讲解详细", "positive"),
    ("包装精美，送人有面子", "positive"),
    ("停车场很大，停车方便", "positive"),
    ("烤鸭皮脆肉嫩，片得漂亮", "positive"),
    ("这个课程讲得深入浅出，收获很大", "positive"),
    ("热水出水快，水温稳定", "positive"),
    ("店员主动帮忙拿行李，很贴心", "positive"),
    ("面条劲道，汤鲜味美，量大管饱", "positive"),
    ("用了一个月，没有任何问题，质量过硬", "positive"),
    ("夜景超赞，阳台就能看江景", "positive"),
    ("信号稳定，网速飞快", "positive"),
    ("孩子考试成绩提高了，老师教得好", "positive"),
    ("床垫软硬适中，睡得腰不酸了", "positive"),
    ("活动力度大，到手价很划算", "positive"),
    ("水果新鲜，甜得很，汁水多", "positive"),
    ("前台小姐姐微笑服务，宾至如归", "positive"),
    ("这款面膜补水效果好，皮肤水润", "positive"),
    ("狗狗寄养期间照顾得很细心", "positive"),
    ("餐厅可以带宠物，对毛孩子友好", "positive"),
    ("自助餐种类丰富，补菜及时", "positive"),
    # ---------------- 负面（negative） ----------------
    ("上菜太慢了，等了四十分钟", "negative"),
    ("质量太差了，用两天就坏了", "negative"),
    ("客服态度恶劣，爱答不理", "negative"),
    ("房间一股霉味，床单还有污渍", "negative"),
    ("电影剧情拖沓，看得昏昏欲睡", "negative"),
    ("手机发热严重，还频繁闪退", "negative"),
    ("衣服缩水严重，颜色也掉得厉害", "negative"),
    ("味道一般般，价格还贵", "negative"),
    ("快递暴力分拣，箱子都压扁了", "negative"),
    ("耳机断连严重，续航也不行", "negative"),
    ("店家虚假宣传，实物和图片差太多", "negative"),
    ("停车收费太贵，一小时要二十块", "negative"),
    ("汤太咸了，齁得慌", "negative"),
    ("售后拖了一个星期都没有回复", "negative"),
    ("景色一般，门票却要两百", "negative"),
    ("笔记本风扇噪音大，像拖拉机", "negative"),
    ("玩具材质有异味，不敢给孩子玩", "negative"),
    ("医生问诊敷衍，两分钟就打发了", "negative"),
    ("APP老是闪退，体验极差", "negative"),
    ("奶茶太甜了，齁嗓子", "negative"),
    ("房间隔音太差，隔壁说话都听得见", "negative"),
    ("赠品说好的结果没发，差评", "negative"),
    ("牛排煎得太老了，嚼不动", "negative"),
    ("安装师傅迟到两个小时，还没装好", "negative"),
    ("款式老气，做工粗糙", "negative"),
    ("健身卡办完就后悔，器械全是坏的", "negative"),
    ("发票开了半个月都还没寄到", "negative"),
    ("服务态度差，问什么都冷着脸", "negative"),
    ("名不副实，踩雷了", "negative"),
    ("等了五天还没发货，客服也不回", "negative"),
    ("讲解员全程念稿子，毫无诚意", "negative"),
    ("包装破损，里面东西都漏了", "negative"),
    ("车位少，转了三圈才找到地方停", "negative"),
    ("烤鸭油腻，皮也不脆", "negative"),
    ("课程水分太多，干货寥寥", "negative"),
    ("花洒出水忽冷忽热，没法洗澡", "negative"),
    ("前台爱搭不理，办理入住等了半天", "negative"),
    ("面汤寡淡，面条还坨了", "negative"),
    ("一个月就坏了三次，太糟心了", "negative"),
    ("房间对着马路，半夜吵得睡不着", "negative"),
    ("网速慢得像蜗牛，视频都刷不动", "negative"),
    ("老师上课照本宣科，孩子听不懂", "negative"),
    ("床垫太硬，睡得腰疼", "negative"),
    ("标价和结算价不一致，坑人", "negative"),
    ("水果都烂了，客服只肯退五块", "negative"),
    ("结账时多收钱，还怪我没看清", "negative"),
    ("寄养回来狗狗瘦了一圈，心疼", "negative"),
    ("宠物不让进，白跑一趟", "negative"),
    ("自助餐补菜慢，龙虾都是凉的", "negative"),
    ("空调坏了没人修，热得没法住", "negative"),
    # ---------------- 中性（neutral） ----------------
    ("今天点了外卖，预计四十分钟送达", "neutral"),
    ("这件衣服是纯棉的，洗的时候注意水温", "neutral"),
    ("酒店距离地铁站步行大概十分钟", "neutral"),
    ("这部电影时长两小时十五分钟", "neutral"),
    ("手机出厂自带贴膜和手机壳", "neutral"),
    ("裤子尺码偏大，建议选小一码", "neutral"),
    ("这家店的营业时间是上午十点到晚上十点", "neutral"),
    ("快递今天下午三点送达", "neutral"),
    ("耳机支持蓝牙5.3协议", "neutral"),
    ("书店每周三有读书分享会", "neutral"),
    ("招牌菜是剁椒鱼头，人均消费八十元", "neutral"),
    ("售后电话是400开头的客服热线", "neutral"),
    ("景区旺季门票价格为一百八十元", "neutral"),
    ("笔记本重约1.4公斤，方便携带", "neutral"),
    ("玩具适用年龄为三岁以上", "neutral"),
    ("医院门诊时间为上午八点到下午五点", "neutral"),
    ("APP需要注册后才可以评论", "neutral"),
    ("奶茶可以选三分糖、五分糖或七分糖", "neutral"),
    ("房间面积大约三十平方米", "neutral"),
    ("店铺支持七天无理由退换货", "neutral"),
    ("牛肉是按克数称重的，一份大概两百克", "neutral"),
    ("安装服务需要另外预约时间", "neutral"),
    ("这款颜色有黑白灰三种可选", "neutral"),
    ("健身房的开放时间是早六点到晚十点", "neutral"),
    ("发票抬头需要在下单时填写", "neutral"),
    ("今天的天气是多云，温度二十二度", "neutral"),
    ("这家店评分四点八分，评论数一千二百条", "neutral"),
    ("停车位共有地下两层", "neutral"),
    ("烤鸭一份包含鸭饼和蘸酱", "neutral"),
    ("课程共十二节课，每节四十分钟", "neutral"),
    ("热水器是储水式的，容量六十升", "neutral"),
    ("前台退房时间规定为中午十二点前", "neutral"),
    ("面条可以加蛋，加蛋另收两元", "neutral"),
    ("这个牌子的产品保修期为一年", "neutral"),
    ("阳台朝向是朝南的", "neutral"),
    ("路由器是双频的，支持2.4G和5G", "neutral"),
    ("老师每周布置一次作业", "neutral"),
    ("床垫尺寸为1.8米乘2米", "neutral"),
    ("商品参加满三百减五十的活动", "neutral"),
    ("水果按箱出售，一箱大约五斤", "neutral"),
    ("前台提供行李寄存服务", "neutral"),
    ("狗狗寄养按天收费，一天五十元", "neutral"),
    ("餐厅有室外座位区", "neutral"),
    ("自助餐的营业时间是中午十一点到下午两点", "neutral"),
    ("空调是变频的，功率一点五匹", "neutral"),
    ("这家店在商场三楼的角落位置", "neutral"),
    ("耳机附赠三副不同尺寸的耳塞", "neutral"),
    ("课程结束后会发放结业证书", "neutral"),
    ("酒店提供免费WiFi和自助早餐", "neutral"),
    ("景区建议游玩时间为半天", "neutral"),
]

# ---------------------------------------------------------------------------
# 2. 实体识别示例数据（声明式写法，偏移由脚本自动计算，保证准确）
#    实体类型：PER 人名 / LOC 地名 / ORG 机构名 / PRO 产品名 / TIM 时间
# ---------------------------------------------------------------------------
NER_SAMPLES = [
    ("张三在北京的华为公司工作，2023年发布了新产品Mate 60",
     [("PER", "张三"), ("LOC", "北京"), ("ORG", "华为"), ("TIM", "2023年"), ("PRO", "Mate 60")]),
    ("李四昨天在深圳的腾讯总部开会，讨论微信新版本的功能",
     [("PER", "李四"), ("LOC", "深圳"), ("ORG", "腾讯"), ("TIM", "昨天"), ("PRO", "微信")]),
    ("王五2015年毕业于清华大学计算机系，现在任职于阿里巴巴",
     [("PER", "王五"), ("TIM", "2015年"), ("ORG", "清华大学"), ("ORG", "阿里巴巴")]),
    ("刘芳在成都的春熙路逛街，买了一部小米手机",
     [("PER", "刘芳"), ("LOC", "成都"), ("LOC", "春熙路"), ("PRO", "小米")]),
    ("特斯拉在上海建立了超级工厂，2022年产量大幅提升",
     [("ORG", "特斯拉"), ("LOC", "上海"), ("TIM", "2022年")]),
    ("赵敏下周要去广州参加广交会，展台在A区",
     [("PER", "赵敏"), ("TIM", "下周"), ("LOC", "广州"), ("ORG", "广交会")]),
    ("华为发布了鸿蒙操作系统，余承东在发布会上介绍了新功能",
     [("ORG", "华为"), ("PRO", "鸿蒙"), ("PER", "余承东")]),
    ("孙杨在杭州参加了世锦赛，打破了男子游泳纪录",
     [("PER", "孙杨"), ("LOC", "杭州"), ("ORG", "世锦赛")]),
    ("2024年春节期间，抖音推出了集卡活动",
     [("TIM", "2024年"), ("PRO", "抖音")]),
    ("马云的阿里巴巴总部位于杭州西溪园区",
     [("PER", "马云"), ("ORG", "阿里巴巴"), ("LOC", "杭州"), ("LOC", "西溪园区")]),
    ("上周五，任正非在深圳接受了记者采访",
     [("TIM", "上周五"), ("PER", "任正非"), ("LOC", "深圳")]),
    ("雷军在发布会上介绍了小米14手机和澎湃OS系统",
     [("PER", "雷军"), ("PRO", "小米14"), ("PRO", "澎湃OS")]),
    ("比尔盖茨曾经担任微软的董事长，公司总部设在西雅图",
     [("PER", "比尔盖茨"), ("ORG", "微软"), ("LOC", "西雅图")]),
    ("京东物流在武汉建立了华中转运中心，双十一期间日均处理百万订单",
     [("ORG", "京东物流"), ("LOC", "武汉"), ("TIM", "双十一")]),
    ("中国航天局2023年在文昌发射了天舟六号货运飞船",
     [("ORG", "中国航天局"), ("TIM", "2023年"), ("LOC", "文昌"), ("PRO", "天舟六号")]),
    ("周杰伦12月将在北京举办演唱会，门票周日开售",
     [("PER", "周杰伦"), ("TIM", "12月"), ("LOC", "北京"), ("TIM", "周日")]),
    ("董明珠带领格力电器推出了新空调，主打节能技术",
     [("PER", "董明珠"), ("ORG", "格力电器"), ("PRO", "新空调")]),
    ("清华大学和北京大学都在海淀区，两校相距不远",
     [("ORG", "清华大学"), ("ORG", "北京大学"), ("LOC", "海淀区")]),
    ("2020年初，武汉爆发了新冠疫情，各地纷纷支援",
     [("TIM", "2020年初"), ("LOC", "武汉")]),
    ("故宫博物院位于北京中轴线，是明清两代的皇宫",
     [("ORG", "故宫博物院"), ("LOC", "北京"), ("TIM", "明清两代")]),
    ("支付宝和微信支付几乎覆盖了全国的商户，扫码支付成为常态",
     [("PRO", "支付宝"), ("PRO", "微信支付")]),
    ("深圳大疆创新科技有限公司推出了新款无人机御3",
     [("LOC", "深圳"), ("ORG", "大疆创新科技有限公司"), ("PRO", "御3")]),
    ("李娜在2011年法国网球公开赛上夺冠，创造了历史",
     [("PER", "李娜"), ("TIM", "2011年"), ("ORG", "法国网球公开赛")]),
    ("小鹏汽车在广州发布了最新款G9，续航里程达到700公里",
     [("ORG", "小鹏汽车"), ("LOC", "广州"), ("PRO", "G9")]),
    ("上海浦东机场日均旅客吞吐量超过十万人次",
     [("LOC", "上海"), ("ORG", "浦东机场")]),
    ("张艺谋导演的电影《满江红》在2023年春节档上映",
     [("PER", "张艺谋"), ("PRO", "满江红"), ("TIM", "2023年")]),
    ("腾讯会议在疫情期间用户量暴增，成为办公标配",
     [("ORG", "腾讯会议"), ("TIM", "疫情期间")]),
    ("茅台集团总部在贵州仁怀，主打产品是飞天茅台",
     [("ORG", "茅台集团"), ("LOC", "贵州仁怀"), ("PRO", "飞天茅台")]),
    ("莫言是山东高密人，2012年获得了诺贝尔文学奖",
     [("PER", "莫言"), ("LOC", "山东"), ("LOC", "高密"), ("TIM", "2012年")]),
    ("比亚迪在西安有生产基地，汉EV是他们的明星车型",
     [("ORG", "比亚迪"), ("LOC", "西安"), ("PRO", "汉EV")]),
]


def build_sentiment_file(path: str) -> None:
    """写出情感分析示例数据（统一 JSONL 格式）。"""
    seen = set()
    counts = {"positive": 0, "negative": 0, "neutral": 0}
    with open(path, "w", encoding="utf-8") as f:
        for text, label in SENTIMENT_SAMPLES:
            t = text.strip()
            if t in seen:
                continue
            seen.add(t)
            counts[label] += 1
            f.write(json.dumps({"text": t, "label": label}, ensure_ascii=False) + "\n")
    total = sum(counts.values())
    print(f"[sentiment] 写出 {total} 条 -> {path}")
    print(f"           分布: {counts}")


def build_ner_file(path: str) -> None:
    """写出实体识别示例数据，自动计算实体字符偏移并校验。"""
    rows = []
    for text, ents in NER_SAMPLES:
        # 校验：实体必须唯一出现在文本中
        offsets = {}
        for etype, ename in ents:
            start = 0
            found = -1
            while True:
                idx = text.find(ename, start)
                if idx == -1:
                    break
                if found != -1:
                    raise ValueError(f"实体 '{ename}' 在文本中多次出现，无法自动定位: {text}")
                found = idx
                start = idx + 1
            if found == -1:
                raise ValueError(f"实体 '{ename}' 未出现在文本中: {text}")
            offsets.setdefault(etype, []).append([ename, found, found + len(ename)])
        rows.append({"text": text, "label": offsets})

    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[ner] 写出 {len(rows)} 条 -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成内置示例数据集")
    parser.add_argument("--output", default=os.path.join("data", "sample"),
                        help="输出目录（默认 data/sample）")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    build_sentiment_file(os.path.join(args.output, "sentiment_sample.jsonl"))
    build_ner_file(os.path.join(args.output, "ner_sample.jsonl"))
    print("完成！")


if __name__ == "__main__":
    main()
