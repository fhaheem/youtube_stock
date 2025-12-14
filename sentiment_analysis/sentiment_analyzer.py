import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import re

# The full transcript content obtained from the 'cat' command
transcript_content = """you you you you you have been the rest. Yeah, let's talk a little bit more about this heat map today. Certain sections did better than others. We've got Nvidia at least in the green, which 
is good news for Nvidia. But Google's down quite a bit today, along with Tesla, what's behind some of the major dips there? Also just hard to ignore that medical and retailer down so much. 
And we've got another question about retail. Well, let's start with the big ones. Why is Nvidia up? Why has Google down so much? I think that this is just some general market caution with m
ost of the stocks being down. When you look at the stocks that are up, to me, those are the really strong players in AI. Google's kind of an anomaly, possibly just some property taking in t
hat one. But we've got Nvidia up, Microsoft, Broadcom, AMD, Oracle, Micron, and Cisco all up. Those are all very central to AI infrastructure. So that's just telling me that while the marke
t is seeing some softness, investors are still interested in these big market leading stocks, which is really good news, I think. Yeah, I think another question. Chris, I'm curious to see w
hat you have to say about this one. Looking at medical and retail, is it concerning at all that retail is down one week after Black Friday? This is supposed to be such a huge holiday shoppi
ng season for retail. Why are we seeing so much red over in the sector? My hunch would be that you saw retail stocks really do well last week, and for that, and I think this is probably jus
t some profit taking, getting out of them and rotating into other names. I see TJX is up today, so to me that's kind of indicative of the trend, because TJX is that treasure hunt retailer, 
they're doing well. Looks like eBay is doing well or did well today. So, I would sense that when you see it going down this broadly, that it's just more of a sector-wide consolidation move.
 All right, good news to start. I know Sharman had wanted to know what we're thinking about the Fed rate cut. That's a really good way to kind of start out with a little look at the economy
 before we get into some of the specific stocks. If you're just joining us for Market Beat Monday, again, if you're from London, joining us live for the first time, thanks so much for being
 here. We love to see you here. Let's talk a little bit about a broader view of the market, guys, of the economy, and then we'll get into the specific stocks that people are putting in the 
chat. We're going to just dive over those and just dominate. But first, let's talk about the economy. Let's talk about that Fed rate cut. Are we expecting it? And the other question is, are
 we looking at a potential 0.25 or 0.5? Thomas, what are your thoughts there? Well, right. So the odds based on the CME's FedWatch tool have kind of firmed for this current meeting, looking
 at a 90% chance for 25 basis points. But when you look farther out, what I see is a lot of uncertainty. The market is not really sure what's going to happen, because inflation is kind of c
ooler, still hot. Labor markets are a little bit weak, but still also resilient. So there are reasons to cut, and really reasons not to cut. So when you look farther out into the curve, it'
s a 90% chance for one this week, but only a 98% chance of that one cut by next year. So there's still a chance that they won't do it even by next June. And then looking deeper down for dee
per cuts, it's only a 70% chance for two more cuts by June, which is really diminished from where it was before. So this meeting, I think, is going to be really important, not just for what
 they do this meeting, but for what they say for the upcoming meetings and how they're feeling about upcoming rate cuts. Because right now, the market wants them, but it's starting to feel 
like we might not get them, or might not get very many of them. Yeah, it will be interesting to see, and I know we'll see some more options for that. Chris, do you have any thoughts on whet
her or not we're going to see a rate cut coming this year? So I believe that you're going to see a 25 basis cut on Wednesday. Fed doesn't like to surprise Wall Street. Wall Street's prime f
or the cut. They're going to do it. I agree with Thomas in general. I guess as an investor, I would agree with Thomas because there's been some skepticism for the last year or so about whet
her or not we really needed two cut rates. But I would say this. I think the first quarter of next year could be very interesting while we wait for Jerome Powell's term to end, but we do kn
ow that Powell's term is coming to an end. We do know that there's going to be a Fed chair coming in that's going to be more in sync, we shall say, with what the Trump administration would 
like, which is lower interest rates. So I do believe that by the summer of next year, we're going to see lower interest rates. And I think that a good way for investors to think about this 
is to not really think about it with a red hat or a blue hat, but just think about it in terms of this is about the government's responsibility to borrow money into borrowing and lower rate
s. And that's why we're going to have lower rates. So I think the rates are coming. The rate cuts are going to come. And it's not because they're being generous to people like us. It's just
 because they need to refinance their debt. Right. That's my take. So all right. No, that makes me think. There certainly is that possibility. And but then you wonder how much independence 
is the new chief going to show because even though they may be Trump friendly, if we get tailwinds forming in the economy, like we are thinking are going to happen. And inflation stays hot.
 Will they still be able to cut rates with hot inflation in place? That's a fair point. We don't know that. We're looking through the crystal ball that is very, it's the cloudy crystal ball
. So let's look back to one of my first comments. And there's a lot of uncertainty in the outlook right now. We're really not sure what's going to happen. And that's got the market kind of 
on edge. And while we're seeing some consolidation and some pulling back, because you know, and the thing is too, even if we don't get cuts, the underlying conditions are still bullish. Bec
ause as things are now, things are OK. They're not fantastic, but they're OK. And we have an outlook for growth and for acceleration. So as long as nothing bad emerges, the market should be
 able to get over whatever it is that upsets them in their weeks at OMC meeting and outcome. I know we have to move on, Bridget, but I'll just close with this one thought for me is that the
re was a comment that I heard last week when the PCE was announced. And it's hilarious because I've heard both Thomas and I kind of say it at different times over the past year. But that is
 that there could be really a dawning that the Fed's target rate of 2%, that 3% is really the new 2%. That the Fed is quietly signaling that they're OK. If inflation goes up as much as 3%, 
it's out of the 2%. So if you're looking at a PC rate of 2.8%, that would be below a 3% target. You can go higher than a 2% target. That's something else that we have to start considering. 
I think that 2% target is really an inflection point. Because the Fed doesn't want inflation to fall below 2% at all, because then they will have to start cutting rates to get it to spur it
 back to activity. We had tepid inflation for a decade. We finally got it to come up over 3%, and it's expanding pretty robustly because we have nice economic activity. But I think if we ge
t it to slow down to below 2%, we will have tipped over into that negative economic situation where the Fed will have to raise rates. And they don't want to get back in that situation where
 no matter how much gas they put into the engine, it won't go faster. That attitude is what led to the inflation problem we had after the pandemic. Certainly the pandemic sparked the proble
m, but the fire was laid by the years and years of easy money policy and trying so hard to get inflation to pick back up. Oh, absolutely. 12 years. Sharmin, I think you had a really good qu
estion today because I think we could go on about this one for a while. There's a lot of debate happening in the comments to it in the chat. A lot of thoughts about this and it obviously is
 going to impact the market. So thanks for addressing it, guys. As we're talking about economic factors here too, I think there's one other news that just came out today that $12 billion pa
yout, the Trump administration just announced for farmers in the US. We're talking a little bit about, are we seeing any market impacts from really rough time for farmers in America this ye
ar? And looking at some of the stocks, we're not seeing it show up very much. So I'm curious to see, do you guys think that this announcement today, this $12 billion aid package for farmers
 is going to have any market impacts? Boy, you know, at face value, it seems like it should because 12 billion, there's a lot, a lot of money. But if you think about it, it's a bailout for 
farmers who are struggling, they're not able to sell their products. I don't think that $12 billion is going to spur activity so much as it will help them pay their bills. So it'll keep the
m from going under, keep the industry from collapsing, but I don't think it's going to spur a lot of activity. I don't think farmers that are struggling right now are going to use that mone
y to buy new tractors. I mean, it doesn't make sense to me. So we may not see an impact from that money that you might expect. Yeah, I think that's a good point. And it leads into some of t
he questions that people are putting in the chat and getting into the AI discussion a little bit, what we saw in the charts, and I've got John Deere pulled up now. They're down a little bit
 this year, but I want to go to Caterpillar. They're up quite a bit this year, it's not because it's an agriculture, it's not so much tied to agriculture, as much as tied to that AI infrast
ructure build out. I know we just had a video on that too that Chris and I did yesterday. Let's talk about the kind of boost some of these traditional ag companies are getting because of al
l of that build out in AI right now. Well, right now Caterpillar has been supported for a long time by global infrastructure spending. There's been a deficit and infrastructure spending for
 a long time, and a lot of the COVID stimulus money went into infrastructure so that's been supporting Caterpillar. It's helping the stock rise this year, but also there's the AI play becau
se the rapid expansion of data centers is only part of it. There's also the outlook for building new power generation facilities. So there's a lot of need for big, heavy equipment globally,
 and that's helping Caterpillar out very much. Yeah, and Deer is also a stock that kind of gets, it gets miscast as only a farming stock or only an ag stock. It's also Deer is leaning heavi
ly into autonomous technology. They're leaning into AI heavily, not just in terms of like the build out, but in terms of what they're actually putting in their own equipment. Right, right. 
There's a bigger, there's a much bigger story there for John Deer as far as, you know, that goes beyond the agricultural sector. Yeah, good point. Well, let's get into some of the AI stocks
 again. There's a lot of different names coming in. I saw these earlier. I think somebody just mentioned them here. Yeah, just trying to get it. Yes, somebody just mentioned NTNX or Zscaler
. We're going to start with Zscaler because that's something we talked about leading into this today. Zscaler is down a little bit. First off, I think Thomas, you can talk about what Zscale
r does, what role it has to play in the AI story, and then why is it down so much right now? Well, Zscaler is a data centric cloud based cybersecurity company. They help businesses not only
 migrate to the cloud, but establish comprehensive cloud security, and then they help them scale, and they are able to scale along with that business. What I see right now in the sell-off i
s in irrational move. They reported a beaten raised quarter, really robust guidance. Got some pretty nice, endless comments involving the report, raising their price targets, leading this m
arket to a new high. Yeah, we had the market pulling back. I think that's tied somewhat to valuation. Zscaler is trading about 65 times earnings right now, which is pretty high, but that's 
pricing in a lot of growth, and that growth is supported by the rise of AI, the rise of digitization, the accelerating use of cloud and AI services. So looking forward, just nine years from
 now, pricing in all of this growth, the stock is trading at only eight times that it's earnings outlook. So today highly valued, long-term, deeply undervalued, I would use this pullback as
 a buying opportunity because I see potential for 200, 300, 400% stock price increase over time as this company grows into its outlook. That's right. Yeah, it leads into another one too. We
 wanted to talk about kind of a similar story. One of the questions I heard from people on videos over the weekend and their comments, thanks again for watching our regular videos too, ever
yone, I really appreciate it. But I heard from people is, why are we seeing really good earnings? We're seeing blowout earnings, and that stock's still pulling back. Let's talk about that a
 little bit. It seems to be a fairly common story in several different sectors right now. Well, I think that... Oh, sorry, I actually go ahead. No, no, no. I mean, well, I think when you lo
ok at something like Z-scaler, I think there is a story going on there, Bridget, that's that you're seeing throughout that cyber security sector. I think that's a sector-specific one, but I
 think there you see a lot of investors that are just uncomfortable with the valuation. It may be just the fact again, like Thomas said, it's hard to understand these valuations from compan
ies that are not... We're not talking about the industrial revolution of 200 years ago, we're talking about... You're talking about this new cloud and AI revolution where what are you reall
y looking at as depreciation? What are you not? And so some of these PE ratios look a little fuzzy, but I think you're generally seeing with a sector like cyber security. You're seeing a lo
t of stocks just trading because they believe the valuations do high. Consumers are taking profits, they're getting out. I think it's gonna be a wonderful opportunity for some stocks. When 
we didn't mention Z-scaler, but it would be cloud strike. And probably also, I think Palo Alto is down a little bit too. So I think there's an opportunity setting up there. I'm gonna let Th
omas then ship in on some of the broader issue for some of the other sectors. Yeah, let's talk about one of the... One of the stocks people are asking about. I know you wanted to talk about
 it earlier too. Thomas was RBRK. That one is actually up today quite a bit. We're right. So, you know, Rubrik is another cyber security play. It is a little bit lower down in the chain of 
what you're securing, but what it really highlights is a couple of things. One is that the cyber security market is very fragmented. Palo Alto Networks is the biggest player. It only has li
ke 2.5% market share. So there's lots of room for all these smaller players to do their thing. And with Rubrik and Z-scaler and some other companies, they're kind of niche specific. They're
 not giving a full comprehensive security. So you need Rubrik along with some other companies to get that comprehensive service. But the big thing coming out of Rubrik's report is that adop
tion and use of AI and cloud and the cyber security that is based on that is accelerating. That is a theme that emerged and a half a dozen or more reports last week were talking Rubrik, Sno
wflake, Guideware, Software, Salesforce, Octa, Credo Technologies, are only a few of the companies that I saw that all reported accelerating use of cyber security and cloud. And that just t
ells me that the AI spending is broadening and it is accelerating and it's still bigger and stronger than we thought. And it is going to drive some strength in these stocks next year. Talki
ng about this market softness today, you look at the earnings outlook and you can kind of see what's happening. Earlier in the year, the market sold off on all these fears. The fears weren'
t realized. We had a very robust rally. So now what's happening is people are taking profits because earnings growth, decelerated from Q3 or is going to decelerate from Q3 to Q4, that gives
 the market reason to pause. But if you look beyond Q4, we have a very, very bullish scenario building in which not only is earnings growth supposed to be positive but over the next five qu
arters from Q4 through the end of next year, we're going to have accelerating growth on a quarter to quarter basis and the estimates have begun to rise. To me, that provides a triple tailwi
nd for the market that just sets it up for a very, very bullish year. To me, in this scenario, the pullback now, any weakness now is absolutely a buying opportunity. All right, very good on
 that one. Again, we've got a lot of names coming in so I'm going to start going through some different ones. Before I forget, we was going to talk about this earlier. I don't want to ignor
e it because this chart is crazy. This is not a stock someone asked about and the chat it's something that I heard earlier today. Wave, if we haven't heard of this one, the ticker is WVE. W
e're up about 164% almost today. Just today, on this tiny little stock, this is a biotech stock. And I know I had you guys look it up a little bit. What's the story behind this huge, huge o
ne day rise? Well, first of all, I actually was kind of surprised to figure out, find some of myself for it. It's not really that tiny of a stock anymore. It's like it's got a $3 billion ma
rket cap. So it's pretty much happening to that range of being a mid cap. But the news today is that they had positive, clinical results for their phase one trial of their experimental obes
ity treatment. It showed significant reductions in body fat and gains in lean mass. So that's encouraging because again, the weight loss market is huge. That the possible addressable market
 here is going to be enormous over the next five to 10 years. And there's room for a lot of different players, but you're going to have to have drugs that obviously work. And there's the de
finition of work is expanding. It's not just about losing the weight, but also losing the weight without losing muscle mass and stuff. So that's why this result seems very encouraging. Now,
 having to have that. It's also a company that's already making revenue. It's already got products and it's already making money and profitable. So this is just a really huge boost to its o
utlook. Right, and keep, but investors should keep in mind that this was a phase one trial. So it's got to get through phase two, phase three. You're probably looking at a couple of years b
efore, at least, before you're going to have a commercial product in this sector. But Thomas' point, this is a company that's already generating revenue, which means they've already got som
e other products in market. I know they're also, I just took a quick look. I know they're also looking at some, they've got some stuff in their pipelines, some drugs in their pipeline, for 
neuromuscular disorders like Dushan and Huntington's disease. So this is one that investors are going to want to watch very carefully. But again, the stocks popped. And it's almost closed a
ll that gap between where it was and its consensus price target right now. So you're going to want to be a little bit careful right now because you could see some aggressive people coming i
n try to short the stock right now. But this is certainly one that you're going to want to keep on your watch list because if that price drops back down a little bit, this is one you might 
want to be getting in and just building a position on for down the road. This is an exciting stock. I feel bad because this is the time that viewers don't love to see this. So when we tell 
you about a stock after its pop, when you really wanted us to talk about wave was down here, I get it. I know. I would have been great to be in. And when you look at the analyst forecast ba
ck in November 11th, they were forecasting pretty much where it popped to today. Those price targets from one bush up at $20. And that was again in mid-November. So there was some time to g
et in on this one. Sorry, it never came up on any of our discussions. Here's we can make a shameless plug for the market beat, the FDA event tool on the market beat site because if you were
 on that and you were looking at the stock and you were on that FDA event, you would know that the results were coming out today. So if you were believing that they were going to have posit
ive results today and you got it on the stock last week or so, you probably are pretty happy this morning. I want to point out that you guys are talking about a rank speculation. Right. Exa
ctly. So it was totally possible. Exactly. It was totally a trigger, but that was not an investment. That was a speculation. Right. Right. Exactly. Small positions. Right. And be ready to l
ose it if the news is bad. Right. But I think you and I are both saying Thomas, I think there's a story here beyond just this draw. And that's what I think investors can take. They're not, 
I would be a lot more skeptical if this was just a, this is a company that was like, you're living in dying on this one drug and there are some biotechs out there that are living in dying o
n the drug. This is not a startup. It's not an experimental company. I mean, they've got a pipeline. They've got product. This expands their base and it's good news for them. I think becaus
e of what this market is, they might see a little bit, you know, accelerated timeline to product launch, but it's still going to be a while. I mean, base one is early, but the good news is 
it was very positive results. It will be much easier for them to move on to the next stages. And as long as they don't come up with any, you know, bad side effects or other reasons to be sk
eptical, it should see all right through all of the rest of the trials and get on the shelves pretty quickly. All right. Well, let's move on. We've had a good discussion on that. That big j
ump we just had. I couldn't ignore today. I wanted to talk about it. Thanks for bearing with us while we got through that one. Let's do e-help wants to hear about Cisco. So we're going to t
alk about Cisco. And then earlier, somebody had asked about light bridge stock. This is LTBR. So I've got that one pulled up now. I'm going to get Cisco pulled up in just a second. Light br
idge. This is a stock that is down a little bit, had a little drop back in mid November and it's starting to climb back up. What do we know about this one? Just what I'm looking at right no
w, Bridget. That's that it's, so this is a nuclear energy play. And what the company's trying to do is develop, they're trying to develop a nuclear fuel design. Right, right, right, right, 
right, right. That go, that replace conventional uranium oxide fuel pellets with this uranium zirconium alloy. So go ahead Thomas, take it from there. Oh, I just, they've got a, it's a lot 
of design integration into these fuel rods that make them more efficient. They operate at cooler temperatures and it's going to be fairly revolutionary for the industry. I think this stock 
popped along with SMR and, and, and, Oaklow because of this robust outlook, the pullback to me is a buying opportunity because there's wicked hot demand for nuclear. But I want to understan
d the fuel, it's just a matter of being approved. It's not about like having to develop it or, or prove it. It's just a matter of right getting, getting approval. And so right, so I just th
ink that wasn't, is approved, the business is pretty assured. You know, this is a pretty tiny stock bridge. This one's only got a $550 million market cap. But one thing I like about it when
 I look at the chart is that it pulled back in late November, but it looks like it found support at a level around $14 that has been a, looks like it was a fairly sperm level of support bac
k in the summer. And it, it's bouncing off of that again and it's trading just about what? 10% or so below, it's 50 day moving average. So I like to, I like to chart on this one and I grew,
 I grew with, I grew with Thomas. This is, I think, a good, a good one to be buying on this. Totally. I mean, this pullback is totally in line with the new scale and the Oaklow pullbacks. C
oncerns about, you know, timelines to production, timelines to commercialization, but this is also a company that's already got some business. Yes. So for it, it's just a matter of progress
ing with this technology and, and, and, and stay, remaining viable while we're waiting for Oaklow and these other nuclear projects to start coming online. Yep. And just while we're talking 
about it, I'm pulling up that Oak, Oaklow chart. It had, again, it's trading right in line as you guys said, Oaklow's very similar to that. All right, let's get to Cisco. Just what I get th
rough. We've got a lot of different names coming in today right now too. So I'm going to get through a few more if we can. So Cisco, we've all known this company's been around. It's, but it
 keeps coming up on the market being Monday discussion. Really bullish chart. I mean, it just all go in the right direction. Right here. To me, Cisco might be one of the safest AI plays tha
t there is. It's a completely ho-hom tech stock. Doesn't make any groundbreaking earth shattering products or technologies. But it is the nuts and bolts of the internet and technology and n
etworking. So all these data centers, all these GPUs that need to be built and connected together are going to be connected together with Cisco products that's being seen in the results. Th
ey've got, you check and make sure before I speak out of turn. But I think our performance and acceleration is present. We got better than expected guidance. Yeah. Let's see here. Right. Gr
owing margins, guidance. All good. Right. And so, and then within this is cash flow and dividends and share, share, share buybacks. So investors that like companies that pay substantial div
idends that buy back their shares, you know, aggressively, semi-aggressively are going to want to buy this stock over other types of AI stocks, which are just pure growth stocks. This is on
e that you can buy, get your income, compound it over time, buy and hold quality stock. And as you said, the chart is pretty bullish right now. I agree. Yeah, it's hard to ignore this one f
or sure. It's a good one. All right, good analysis on Cisco. Again, so many different names coming in. Well, let's see where to go. I've got data vault pulled up. So we're going to go to th
at one next. We've talked about this chart plenty of times on the show. Data vault has had a kind of, I mean, it's a crazy amount of volatility. That chart is a little bit wild looking at t
hat right now. What's going on with this stock? I'll need to check with the, the, the, the, the details, but I think that it's still the same story. It's got a good business plan. It's got 
a good outlook. It's got some affirmation with new partnerships that have provided some funding. I don't think that institutions are analysts are quite on board yet. So what we're seeing ar
e retail investors getting excited and fighting it out with short sellers. Right now we've got two analysts. One's a sell, one's a buy. Their consensus is $3. That's almost 100%. Ownership,
 institutional ownership is less than 1%, which is real low. They have been accumulating, but they let, I mean, the amount that they own is risk is, it's no, it's nothing, you know? And the
n short interest is 11% and rising. So like I said, we've got, you know, limited market support. We've got retail investors buying and buying the stock, buying the dips. We have short selle
rs, you know, capping gains and, and pressuring the market. That's what we have volatility. And I would expect that to continue until the company starts, you know, producing something reall
y has some really rock solid something to show for its work, its efforts. And that might not be for a while. Yeah. All right, very good. All right, we've got a few different ones to talk ab
out here now too. Let's talk about next-gen energy. I think this is when we mentioned earlier too. Next-gen energy is one. And then we'll talk about NTNX as well, new to NX. I believe that'
s a cloud computing company. Yeah, I can, yeah, I can start the project. Okay. Because, yeah, so I think you said, somebody was asking about the buy the dip opportunity on new NX and you ca
n't, I think it's pronounced new TANX. I'm not totally sure on that. You're probably right, yeah, sorry. All right. No, no, that's no problem. So what I noticed in this talk was, yeah, it's
 taken, you know, it really kind of fell out of bed here since about the beginning of November when it reported earnings. And the reason there is because something Thomas was alluding to wi
th the cybersecurity stocks was a lot of it. There's a lot of companies are saying, you know, we're investing in cybersecurity. We're going to be making these, these buys. And one thing tha
t happened with new TANX is that they reported that they're going to have to realize some revenue later on in some future quarters. So the stock was priced as if that revenue was coming soo
ner than it is. It doesn't mean that that revenue's not coming. It just meant that the market probably got ahead of itself. And I think so it that so people are coming out of the stock. So 
as far as, you know, should you buy the dip or not, really it just depends on if you believe the company, if you believe that they're going to eventually realize that revenue, then yeah, th
is looks like a great dip to buy because the stocks down now almost 60% below its consensus target. I'm not seeing analysts change their consensus price target. So if you're not seeing, I d
o see one from Northland securities that dropped it, a fairly significant amount. But, you know, pretty much a lot of these analysts are, and even that price target was, you know, wasn't th
at far below the consensus. So, you know, right. I think the company's pretty well positioned for today's times. Maybe the market helped me a little bit ahead of itself because its business
 is providing a platform and tools for building and managing your cloud network. Right. So like right now we've got many operators building multi cloud networks where they're working with G
oogle and Microsoft and Amazon and Oracle and all these other companies in some way for some of their products and they need to have these clouds and these platforms kind of connected and l
inked in a way that they can manage them realistically for their enterprise. That's what Newton makes to us, new TANX. Yep. So right now with the price pullback, very significant pullback, 
but we're approaching support at this critical level, which is like the midpoint of a long-term trading range. There was really strong show of support at this level, middle of last year. So
 I would expect to see it happen again this year. Indicators show the market's pretty overbought, I mean, oversold. So when we get down to about $44, $45, to me that would be a trigger poin
t for buying, for investors though, you might want to wait to see the market actually do that. There is the risk that it could continue to fall. If we get below that pivot point, the sell-o
ff could get really, really aggressive. But until then what I'm seeing is a market approaching a bottom, a potential place to rebound. And I would expect to see that rebound start to form o
nce we hit the $45 region. All right, very good. Let's get to next-gen real quick. We've had a couple of people asking about that one. I gotta get that. Yeah, what's that ticker? Next-gen e
nergy is NXE. I'm gonna make sure I've got the right one there. Sorry, guys. A lot of comments to sift through. I'm doing my best to look at the road. Next-gen, that's the right one, Bridge
t. Yeah, next-gen energy that looks like the right one. This is a smaller company. I do think it's been on here before, yeah, as a Uranium story. Yeah, it's a Canadian company, Uranium expl
oration. I would say that the chart looks better than most of the other stocks that we've looked at that are in this group. So I'm gonna assume that it's already got some revenue going on. 
Because the ones with that revenue. No, I'm not sure about, no, it doesn't. Because I was just thinking about that time. So I think I've written about this one before, and they just got app
roval for their one project, and that's their maiden, that's their maiden mine, I should say. Right. So they're not generating revenue. Obviously they're not profitable then, but there's en
thusiasm because the project is going through. Right. Yeah. Well, that's good. I do think the mining stocks, mining stocks in general, are very interested in talking about right now. Anythi
ng more specific, Thomas, that you wanna talk about with this one? I just see in the news that happened few days ago, they got their first contract with the government, US government, which
, you know, I should assure future revenue. So that's why the stock is up. It's probably got a shorter timeline to production than some other companies. It's got government contracts. So th
e outlook has been de-risked to a degree, and market dollars are starting to flow in. Okay, very good. I'm gonna give a couple of other names here for people to look at. Let's look at MRVL.
 Apparently they lost a big contract, is it still a good buy? That's what Joe wants to know. And then Amazon has been asked a couple of times. I don't think we talked about that when we wer
e looking at retail today. So I can look at that because it's probably a little bit easier before we get to the other one. MRVL. Are we looking at Marvel right now? We're looking at Amazon.
 I'm sorry. Let's pull up Amazon. Talk about that. Chris, why don't you talk about Amazon real quick and then Thomas, you can look at the Marvel. I'm looking at Marvel. Okay, perfect. So he
re's a look at the chart for Amazon. Looks like we're down about 2.5% today, or in the last five days almost. Yeah. It's kind of chopping around here a bit a little bit. It spiked up after 
it's earned a report. And then it kind of sold off like all of the tech stocks did. But to me, there's really nothing here that I certainly haven't heard any reason for me to think that thi
s stock isn't, that this isn't something that kind of a garden variety dip here for investors to look at. The company is, they're kind of firing on all cylinders right now and they're getti
ng into that time of year that's going to be very big for their e-commerce business. Obviously, and then there's the AWS, there's the ad revenue. I'm not seeing anything here. I'm looking a
t the, I'm looking trying to kind of come through any headlines here to see if there's any specific reason why Amazon's dipping. But I kind of look at this as a garden variety dip. And, you
 know, I don't think. This is just speculation, speculation on my part, but I know that consumer confidence discussion that report about consumer confidence being down came out about around
 this low point for this stock in November. And so, I don't know, who knows if that's what's involved in any of this, but like you said, there's a lot of good news for Amazon, looking at th
e consensus price target. There's some really high estimates out there for Amazon right now. Right, I mean, I think that dip that you see from the beginning of November, around November 20t
h, that's perfectly in line with what you saw with the rest of the Mag 7. And that was the whole AI bubble story. There's too much money being spent on data centers, too much money by the h
yperscalers. And that, and then now you see since about the 20th of November, so the stock's been turning around a little bit. Again, I think we're just, it's the garden variety dip in Amaz
on. I just don't see anything there that should make, if you're bullish about Amazon, I don't think there's anything there that you should be that concerned about. All right, Thomas, let's 
move on to MRVL. What have you found with that stock so far? Right, so it looks like this dip is a buying opportunity. What happened today is benchmark downgraded the stock based on what I 
will call the speculation. They believe that Marvell has lost some design business, which will affect future revenue, but it's not been confirmed. And this is in the face of last week's rea
lly robust earnings reporting, which it reported a beaten raised quarter, raised guidance outlined a robust long-term outlook. And smart to numerous price target increases and upgrades. So 
the company is supported by AI, it's supported by normalization in the end market, and industrial chip demand. It's got a pretty robust outlook for growth. The outlook is improving, except 
for this one analyst who did cause the stock price to decline. But right now, I think that that's just a little bit of fear. It's a brick on the wall of worry. This market is climbing highe
r right now, and it will probably continue to do so until there is some indication in the revenue outlook that it's not as good as we think it is. And even if it loses the Amazon design pro
ject, it's still a very, very prominent company. I don't think it's gonna hurt at that bad, because right now, business is booming. Yeah, that looks a lot of positive science here. The anal
yst forecast are still so good for this one. But it's not a name we talk about often. Does it have kind of a niche area in the AI story? Well, it's an industrial chip maker. So it's making 
a lot of connectivity products, but also some power control and industrial application chips. So it'll have some data center business, but we'll also have a lot of business at other broader
 array of industries, which is pretty good for its business long term. One of the things that I wanna point out is like a takeaway from the analyst chatter last week is that material streng
th is expected to drive results for at least two years. I mean, that's a lot of strength, the two years material strength. So we're expecting pretty solid gains on a quarter to quarter basi
s for the next eight quarters. To me, that is not spelled a top for this market. Interesting. All right, well, we've got a couple of other names. A familiar one again, let's do Netflix. And
 then let's talk about an OTC one. We've got somebody who wants to hear about R&WF. So we'll do both. Let's start. I'm gonna give Chris. Chris, let's have you look at Netflix. And then Thom
as, if you wanna look up, R&WF and OTC energy play it sounds like. Okay, to Netflix. There were a few different questions about Netflix. Sorry, I missed some of those earlier. It looks like
 it's down quite a bit right now. Yes. So you wanna, so I guess speculation is the theme of the day here. So the, I mean, the stocks down on Friday, they announced that they were going that
 their bid was accepted to buy Paramount right or not, was it Paramount or? Yes, that's right. I forgot it was at a warrant. Yes, there's some kind of merger business. That's right. Yeah, s
o they were, I'm sorry, they were, they were named as buying Warner Brothers. That's what I was trying to say. Warner Brothers, Paramount's the one making the hospital bid in response. But 
so the whole idea was Netflix popped right after the news and then all the sudden Paramount got there, brought in the hospital bid, they're challenging the bid. The White House somehow is 
involved in this. It's just, it's become a mess. The dip is there because there's speculation that the bid might not go through or that Warner Brothers may come back and demand that Netflix
 sweeten the pot and sweeten the deal. Again, this is, the stock is drifting down on speculation just like it shot higher on speculation. Yeah. I'm not, you should be, if you're going to be
 interested in Netflix, you're interested in Netflix for a lot of different stories, not just this story, is how I would put it. Yeah, again, I apologize, I should have brought this up earl
ier when we first started talking because this was such a big headline a weekend, I almost forgot about it. Let's talk a little bit more about what you said, Chris, but if you're in Netflix
, we'll be interested in a matter of what the headlines are. I think we see different stories like this often where a headline will move the stock in big ways like this. How should investor
s who do believe in Netflix or like the stock as it is despite any merger discussions? Is this a chance to buy it on a dip? Is this a chance to, are there any stop losses to consider? If yo
u're already in Netflix holder, what should you do when there's some headlines moving a stock like this? Yeah, there's, I mean, there's certainly some downward momentum on the stock. I mean
, the MACD is negative and it's not showing signs of flattening out. So that would be some concern that you could, that there could be some more downward pressure. On the other hand, the RS
I is down around 36 right now. So it's not an oversold territory yet, but it's heading there. So, I'm not seeing any significant reason for there to be, for investors to be panic selling ou
t of this. And I would think that there could be a fairly nice buying opportunity, especially if it dips a little bit more. But the reason why you like Netflix is because it's clearly winni
ng the streaming wars. And certainly if they're successful in winning the Warner Brothers business, that's kind of the knockout punch because it just, it's going to have just this vast libr
ary of content that they get access to that doesn't require them to generate new content, original content, which is a drag on their earnings a little bit. So, and with the revenue they've 
got coming in with ad revenue, with their venture into live sports, Netflix has a lot of reasons why you can be bullish on the stock with or without Warner Brothers. But certainly you could
 see the stock chopping around right now as long as there's this headline pressure on it of, is the deal gonna go through? Is the deal not gonna go through? But again, if you like Netflix, 
I think you wouldn't be saying I like Netflix just because the Warner Brothers deal. I think that's kind of the cherry on the top of the Sunday, but there's a whole lot there to like if you
 other than that. Yeah, I think that's a smart way to look at this. What's going on? Really good comment from Gabe saying, if the deal doesn't go through, the stock could go back up immedia
tely. If the deal does go through, it will likely go back up more slowly. That's a good opinion to put out there too, because there is possible implications depending on this deal, but Netf
lix is still Netflix, no matter what happens, right? Well, right, I mean, if the deal doesn't go through, I like his comment. If the deal is a good stock, it will hire immediately, because 
that means that that's not, that's money that they don't have to pull out. That's money that they're, that's going to be a creative for their bottom line. But even if the deal does go throu
gh, it's not like Netflix can't afford it. So again, there's reasons like Netflix, the Warner Brothers story is kind of noise right now. I'm not saying there's not a story there and it's no
t significant for them, but it's not really, it's not the be on end all for Netflix. You know, my question for Netflix is, what are they going to do with WB? I mean, they get the content, I
 get that for it, because they're going to want to put that on their platform, but then are they going to still use like the studios and things, because they've got their own studios. Will 
they buy the assets and then sell off the physical property? I'm not saying that. That's a great question, Thomas. I know that that's a separate part of these negotiations. I believe what w
ent on right now is, what is the, because from what I read on Friday, Netflix has already said that they'll honor any contracts that are already in place. So moving his distribution, going,
 you know, how, is the big concern was going to be, is Netflix going to basically say, none of these movies are going to go to the theaters first, it's just all going to go direct to stream
ing, and Netflix has already said, no, any additional, any contracts that are already in place, we're going to honor, but I, but thank you for bringing that up, Thomas, because that's a rea
lly good point. Right. That's part of the issue here with the regulators is, are they going to make, are they going to make Netflix honor contracts that are not signed yet and say like, it'
s good, it's going to be a three year window or a five year window, where you have to allow movies to go into the theaters, into IMAX. Again, I, I think that's noise, because I really don't
 think Netflix really cares all that much about it. So I think again, they've got the content library. I mean, you're talking about the DC universe, you've got the Harry Potter, you know, t
he Harry Potter universe. There's a lot there that they would have access to that, you know, whether or not the movie goes out first into the movie theaters, I think is really not that impo
rtant to them. I know this is, this is another speculative rabbit hole that we can go down for a long time, but right now it's just all destruction. It's all destruction. We'll go the rabbi
t hole, Bridget. All the what ifs. So we're going to get out of that rabbit hole and we're going to move on to the next talk on the list. This is a really small company out here. R and W F 
let's talk about that one, Thomas. Well, the first thing that I want to say is that trying to figure out what this company does made my brain hurt. This is schizophrenic. They're chasing gh
osts and shadows, trying to figure out what they're going to do. They used to be biodiesel and I think they still have some of that, but they shifted and they're also services for cannabis 
and mushrooms that include cultivation and genetics and financial services. But now they're proposing a merger with a fusion energy company, which is even a whole nother kind of a business.
 And it's like, what are you guys doing? And what I see in the new stream is like no revenue, no earnings, no reason to buy, no institutional coverage, no analyst coverage, and the chart lo
oks real sketchy. Because the stock is under a penny. The highest that's been in the last five years is one and a half pennies. It looks like today we hit a resistance point that aligns wit
h prior price action that could most likely cap the gains. It looks like the rally that we've seen over the last couple of weeks in this stock is over or approaching its end. And I don't th
ink it's going to end very well. Things we're taking to look at it. Again, it's hard to understand what these teeny tiny companies are doing. We like to talk about small stocks. It's always
 fun to talk about stocks before they get huge. But usually with their under a dollar, we don't cover them that often on the channel just because there's so many of these teeny tiny compani
es out there like that. And this is a teeny tiny company. The point of market really is $19 million. Yeah, exactly. I mean, that's not even enough for most other companies to get started. T
hat's not enough to list on the on exchange. It's it's it's it's it's it's it's it's it's it's when I hear all of the things that Thomas said about the businesses that the co
mpany was in and now the pivot to be I again, speculation that's the word of the day, I guess, for us is I think this is a company that's looking to get into somewhere where they can be bou
ght. They're looking to find an industry that they get in that they become an attractive target for somebody. Yeah, whatever. Yeah, you know, somebody started up and they got investors to g
ive money. But what are they doing with the money? Right. Yeah, there's not much there's not much to look at here. Yep. Interesting. All right, let's go to BBBY. That's one that's come up a
 couple of times here. And then I want to talk about let's see what's the next one. Toast, that's another really small one to talk about. I know we're getting close on the time here, guys, 
but we didn't cover as many stocks as we normally do. So let's keep it going. Toast, you said it was the other one? Yes. That's that's that's in beyond. Oh, my goodness. We have not talked 
about this one. And that's an interesting one to bring up. Yeah. Yeah. BBBY, Best Buy, or BBBY. BBBY, which is bed-bath and beyond. I don't know if this company even do they still have any 
stores out there anymore? Oh, no, they were bought by somebody else. This was like three or four years ago. They were bought. Yes. And they were turned into like an e-commerce fulfillment c
enter or something. Yeah. It's an interesting story. Is this worth getting into it any point? I mean, it looks pretty dead to me right now. I need to dig into it more, but I don't, it doesn
't look very good. It's interesting to see analyst consensus price target is still pretty high, but are any of us new? I mean, this is very interesting to actually see any analyst still rea
lly covering it much. Right. OK. So this is this overstock.com bot them, turned it into their fulfillment center all online. But now the company that owns all of this collectively is trying
 to bring back the physical bed-bath and beyond stores. So I mean, I don't know, maybe. Maybe. Yeah. It's I don't see a lot of traction in the details. Yeah. So. All right. Well, interestin
g one to look at. Things for bringing that up in the suggestion. Thomas, I want you to look at another one. Michael asked about DLO. It sounded like it interests some interesting potential 
moves happening with that one. So we'll talk about, have you talked about DLO as one of your last ones to talk about? And then what was the other one we said that we were looking into it al
ready? Oh. Toast. That's right. Yeah. Talking about toast. Yeah. So this is a ticker symbol. Here's T-O-S-T. This is a technology company. They have a cloud-based cloud-based platform that 
integrates point-and-sale systems for restaurants. And the whole idea is you're streamlining the front of the house and the back of the house operations. I remember when this company went p
ublic in 2021 and it kind of took off a little bit. And things have gotten kind of choppy since then. To me, this is a, you know, this is a, you're going to want to invest in this stock if 
you believe and you see a stronger recovery going on, especially in the areas of dining out and that consumer become stronger. You know, the earnings weren't great. They weren't terrible, b
ut they missed on earnings. They were up a little bit on revenue. They were up, maybe about what? 20% on revenue year over year. They were up, they were up solidly on earnings. They were up
 100% on earnings year over year. But, you know, the market didn't seem to be too impressed by it. Again, I see that the market is a little bit more I see this as being, it's going to be a 
play on, there's such a niche company that I think it really just depends on how that niche is doing. That's the whole thing is the company is so niche. And it's really for that specific au
dience. Yeah, it does look like it has some upside here too, which is interesting to see. All right, very good. Well, it looks like we've got, somebody has been asking for a while. I hear y
ou, I see you. I'm going to have you Chris, look up, look up one of these. I'm just going to pick the first one. We can't get to all of them, kidzone, but it will it's to NRXP. Why don't yo
u look that one up? Another one he asked is KRO. I haven't heard of either of these. So, see if one of those works. And then let's do the one that you were looking into with DLL, right, Tho
mas? DLL, right. This looks like an interesting play on emerging markets. It's a Fintech payment processor based in Uruguay. So, doing a lot of business in Latin America and internationally
, growing. It's been sustaining like a 45% CAGR for years. It's profitable. It's got some pretty good analyst coverage. 11 covering it, moderate by rating. 16% upside at consensus. Price ta
rgets have been increasing this year. Coverage is increasing. Institutions own 90% and they are, well, they distributed this past quarter, but they've been buying on balance. 90% interest i
s pretty robust. And they like the stock. So, yeah, it looks good to me. It's definitely a good play. Looks like the chart, the stock price bottom, you know, last year has been kind of stru
ggling to get traction. This year we moved up above some moving averages. Looks like we might get a long term high in the next couple of weeks, a couple of months maybe. If we get that, I w
ould call this market in reversal, which is another good thing. So yeah, this will be one to put on the watch list for sure. All right, interesting. Michael, things for bringing that went u
p. I see a lot of other last minute requests. I'd love to get to them. I've already kept these guys longer than I promised them I would. So we're going to do this one as our last one and th
en close up for the day. All right, which one did you pick to look at, Chris? Oh, I picked the first one you gave me, NX and our XP. So, Bridget, yeah, it's great. We started with speculati
on. We're going to end with speculation. And this is a biotech again. Clinical stage, specialty bio farm company. So things that investors have to realize about this. Very tiny companies, o
nly got a $63 million market cap. They are not generating any revenue. They're not profitable. From what I can see, they're years away from becoming profitable. Their lead candidate is a pr
oduct called NRX 101. And that is a drug that they're using to treat depression, including suicidal depression. They just announced last week that they were amending its new drug filing to 
include the use of NRX1 and not only for not only the treatment of depression, but also for suicidal depression. So again, I think the stock might have gotten a little bit of a bump from th
at, although I'm seeing it did get a little bit of a bump from that. But it's coming down. Again, this is a speculative play. I guess I'd say it's kind of a biotrown risk stock. This is yea
rs away from being anything conclusive for investors. Interesting. We had quite a few people asking about different biotech names. I think we're overdue for a biotech video. So we will get 
to that one soon. I'll write down some of these names to see if I can get them in a biotech video coming up for yet this month sometime. Well guys, thank you so much for your time today. I 
know it was a little bit longer than we normally do, but I really appreciate you guys sticking with us. Remember, one of the things that I've been doing in videos now is talking about Briti
sh Buys. Really hard. If you haven't been there yet, just go visit the Swung Page. Go visit that British Buys page. It's just MarketBeat.com slash British. It's an interesting list. Growing
 quite a bit, we have a lot of different names on there. And I'm adding a different one every time we do a video. And today we talked about a lot. And I honestly can't even tell you which 
one to talk about to add to the list. I think we were talking about some stocks that are doing really well that are down right now for really no good reason. It was it, not Rubric's not dow
n. It was a Z-scaler that's down. Yeah. Was Z-scaler was a buy that, yes, Z-scaler had a good earnings, but is down a lot. And I did think that that one was really interesting to look at. S
o I think I'm going to go with that one. That's my British Buys pick. Is Z-scaler? Just because I thought that this chart was interesting today. Looking at how much it's down and comparing 
that to where earnings was and how well they did, is that the best thing to be added? I have no idea. But that's what's going up this time. I'm British Buys. And I'm going to put that up if
 you haven't looked at it yet. Go check out the British Buys watch list and see how well we're doing. The first one I added was a Market Beat Monday. And I added NBIS. I know that's one of 
the ones that some people wanted to hear about today. We'll check up on it. You know what? Let's just do it. Let's just go to British Buys really quick and see how it's doing since I got it
. I think it was doing pretty well at least originally. It has moved around a lot though. Let's talk about volatility with some of these names. NBIS is one where we're going to continue to 
see some volatility, right? Chris Thomas. And BIS? Yes. You're going to still see some volatility there. I would agree with that. Yes. Yeah. It looks like I'm up about 16.5% since I added i
t just a few weeks ago. Just a few weeks ago, I can't remember. November 17th is when we added it. So yeah, it's up a pretty good amount. Give you a quick look at that one. But yeah, if you
 haven't met the British Buys, this is what it looks like. You can go check it out. Thanks again for joining us, everyone. Sorry for the quick ending, but I had us going long. I hope you'll
 join us again. We're out next week for Market Beat Monday. I'm at a town, but I'll be back again over the holiday season. I hope you'll stick with us then. Thanks again for watching. Every
one is always happy investing."""

# Initialize the VADER sentiment intensity analyzer
analyzer = SentimentIntensityAnalyzer()

# Define a more comprehensive list of stock names and ticker symbols
# Mappings: {lowercase_mention: (Ticker, Full_Name)}
stock_mentions_map = {
    "nvidia": ("NVDA", "Nvidia"),
    "nvda": ("NVDA", "Nvidia"),
    "google": ("GOOGL", "Google"),
    "googl": ("GOOGL", "Google"),
    "tesla": ("TSLA", "Tesla"),
    "tsla": ("TSLA", "Tesla"),
    "microsoft": ("MSFT", "Microsoft"),
    "msft": ("MSFT", "Microsoft"),
    "broadcom": ("AVGO", "Broadcom"),
    "avgo": ("AVGO", "Broadcom"),
    "amd": ("AMD", "AMD"),
    "oracle": ("ORCL", "Oracle"),
    "orcl": ("ORCL", "Oracle"),
    "micron": ("MU", "Micron"),
    "mu": ("MU", "Micron"),
    "cisco": ("CSCO", "Cisco"),
    "csco": ("CSCO", "Cisco"),
    "tjx": ("TJX", "TJX Companies"),
    "ebay": ("EBAY", "eBay"),
    "caterpillar": ("CAT", "Caterpillar"),
    "cat": ("CAT", "Caterpillar"),
    "john deere": ("DE", "John Deere"),
    "de": ("DE", "John Deere"),
    "zscaler": ("ZS", "Zscaler"),
    "zs": ("ZS", "Zscaler"),
    "cloud strike": ("CRWD", "CrowdStrike"), # Mentioned as "cloud strike"
    "palo alto": ("PANW", "Palo Alto Networks"), # Mentioned as "Palo Alto"
    "rbrk": ("RBRK", "Rubrik"),
    "rubrik": ("RBRK", "Rubrik"),
    "snowflake": ("SNOW", "Snowflake"),
    "snow": ("SNOW", "Snowflake"),
    "guideware software": ("GWRE", "Guidewire Software"),
    "gwre": ("GWRE", "Guidewire Software"),
    "salesforce": ("CRM", "Salesforce"),
    "crm": ("CRM", "Salesforce"),
    "octa": ("OKTA", "Okta"),
    "okta": ("OKTA", "Okta"),
    "credo technologies": ("CRDO", "Credo Technology"),
    "crdo": ("CRDO", "Credo Technology"),
    "wave": ("WVE", "Wave Life Sciences"), # Context indicates this is a specific biotech stock "Wave" with ticker WVE
    "wve": ("WVE", "Wave Life Sciences"),
    "netflix": ("NFLX", "Netflix"),
    "nflx": ("NFLX", "Netflix"),
    "amazon": ("AMZN", "Amazon"),
    "amzn": ("AMZN", "Amazon"),
    "marvel": ("MRVL", "Marvell Technology"), # Context indicates this is "Marvell" with ticker MRVL
    "mrvl": ("MRVL", "Marvell Technology"),
    "r&wf": ("RWF", "R&WF"), # OTC stock, company name is mentioned as R and W F
    "rwf": ("RWF", "R&WF"),
    "bbby": ("BBBY", "Bed Bath & Beyond"), # Although defunct, it's discussed
    "toast": ("TOST", "Toast Inc."),
    "tost": ("TOST", "Toast Inc."),
    "next-gen energy": ("NXE", "NextGen Energy"),
    "nxe": ("NXE", "NextGen Energy"),
    "lightbridge": ("LTBR", "Lightbridge Corp."),
    "ltbr": ("LTBR", "Lightbridge Corp."),
    "nexp": ("NRXP", "NRx Pharmaceuticals"), # User mentioned NRXP, text mentions NEXP
    "nrxp": ("NRXP", "NRx Pharmaceuticals"),
    "dlo": ("DLO", "DLocal"),
    "kro": ("KRO", "Kronos Worldwide"), # From user prompt example
    "nbis": ("NBIS", "Near Intelligence"), # From user prompt example
    "paramount": ("PARA", "Paramount Global"), # Context of Netflix bid
    "warner brothers": ("WBD", "Warner Bros. Discovery"), # Context of Netflix bid
}


# Prepare a more robust regex for finding stock names/tickers
# Sort keys by length to match longer names first (e.g., "John Deere" before "John")
sorted_stock_keys = sorted(stock_mentions_map.keys(), key=len, reverse=True)
stock_patterns = {
    key: re.compile(r'\b' + re.escape(key) + r'\b', re.IGNORECASE)
    for key in sorted_stock_keys
}

# Dictionary to store analysis results
stock_analysis_results = {}

# Sentence tokenization
sentences = nltk.sent_tokenize(transcript_content)

for sentence in sentences:
    for mention_text, (ticker, full_name) in stock_mentions_map.items():
        if stock_patterns[mention_text].search(sentence):
            if full_name not in stock_analysis_results:
                stock_analysis_results[full_name] = {
                    "ticker": ticker,
                    "mentions": 0,
                    "positive_score_sum": 0.0,
                    "negative_score_sum": 0.0,
                    "neutral_score_sum": 0.0,
                    "compound_score_sum": 0.0,
                    "sentences": [] # To store sentences for context or review
                }
            
            stock_analysis_results[full_name]["mentions"] += 1
            sentiment_scores = analyzer.polarity_scores(sentence)
            stock_analysis_results[full_name]["positive_score_sum"] += sentiment_scores['pos']
            stock_analysis_results[full_name]["negative_score_sum"] += sentiment_scores['neg']
            stock_analysis_results[full_name]["neutral_score_sum"] += sentiment_scores['neu']
            stock_analysis_results[full_name]["compound_score_sum"] += sentiment_scores['compound']
            stock_analysis_results[full_name]["sentences"].append(sentence)
            # Break to avoid double counting if both name and ticker are in the same sentence
            break 

# Final aggregation and sentiment determination
final_results = []
for stock_name, data in stock_analysis_results.items():
    if data["mentions"] > 0:
        avg_compound_score = data["compound_score_sum"] / data["mentions"]
        
        sentiment = "Neutral"
        if avg_compound_score >= 0.05:
            sentiment = "Positive"
        elif avg_compound_score <= -0.05:
            sentiment = "Negative"
        
        final_results.append({
            "ticker": data["ticker"],
            "stock_name": stock_name,
            "mentions": data["mentions"],
            "sentiment": sentiment,
            "score": f"{avg_compound_score:.2f}"
        })

# Sort by mentions in descending order
final_results.sort(key=lambda x: x["mentions"], reverse=True)

# Generate markdown table
table_headers = ["Ticker Symbol", "Stock Name", "Mentions", "Sentiment", "Score"]
markdown_table = "| " + " | ".join(table_headers) + " |\n"
markdown_table += "|---|---|---|---|---|\n"

for row in final_results:
    markdown_table += (
        f"| {row['ticker']} | {row['stock_name']} | {row['mentions']} | "
        f"{row['sentiment']} | {row['score']} |\n"
    )

print(markdown_table)
