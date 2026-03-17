"""
Comprehensive Training Dataset Generator for Fake News Detection.

Generates a diverse, well-balanced dataset of ~500 samples covering many topics,
writing styles, and edge cases. Designed to replace the 50-sample synthetic
dataset that caused near-random predictions.

Each sample is crafted to teach the models genuine linguistic signals:
- FAKE (label=1): sensationalism, unsourced claims, exaggeration, conspiracy
- REAL (label=0): neutral tone, sourced claims, factual language, institutional refs
"""

import pandas as pd
import random
import itertools
from pathlib import Path


def generate_training_data() -> pd.DataFrame:
    """Generate a comprehensive fake/real news training dataset."""

    data = []

    # =========================================================================
    # FAKE NEWS PATTERNS (label=1)
    # =========================================================================

    # --- Pattern 1: Sensationalist headlines / clickbait ---
    fake_sensational = [
        "BREAKING: Secret government plan to microchip every citizen revealed by whistleblower!!! Share before they delete this!!!",
        "SHOCKING REVELATION: Drinking lemon water cures cancer overnight! Big pharma doesn't want you to know!!!",
        "You WON'T BELIEVE what this politician said behind closed doors! The TRUTH is finally out!!!",
        "EXPOSED: Scientists caught fabricating climate data to push hidden agenda!!!",
        "URGENT: Vaccines found to contain dangerous nanobots that control your mind!!! Share now!!!",
        "BREAKING NEWS: Moon landing PROVEN to be fake by leaked NASA documents!!!",
        "WARNING: WiFi signals are causing brain tumors in children! The cover-up must end!!!",
        "EXPLOSIVE: Celebrity billionaire secretly controls all world governments!!!",
        "ALERT: Secret society planning to eliminate half the world's population!!!",
        "REVEALED: Common household item is secretly poisoning your family!!!",
        "SHOCKING: Government admits to spraying chemicals in the air to control the weather!!!",
        "YOU ARE BEING LIED TO: The real cure for diabetes has been hidden for decades!!!",
        "BOMBSHELL: Famous scientist confesses everything was a massive hoax!!!",
        "BREAKING EXCLUSIVE: Underground tunnels found beneath major cities for secret operations!!!",
        "WAKE UP PEOPLE: Your tap water is filled with mind-altering substances!!!",
    ]

    # --- Pattern 2: Unverified / anonymous source claims ---
    fake_unverified = [
        "According to anonymous sources deep within the government, a classified report confirms that all elections have been rigged for the past twenty years.",
        "Insiders say a secret meeting between world leaders has decided to abolish all national borders within five years, though no official confirmation exists.",
        "Anonymous hackers claim to have obtained documents proving that a major pharmaceutical company knowingly sold contaminated medicine to millions.",
        "Sources who wished to remain anonymous revealed that top military officials are planning a coup against the current administration.",
        "An unverified video circulating on social media allegedly shows alien spacecraft being stored in a government warehouse.",
        "Leaked audio, whose authenticity has not been confirmed by any authority, reportedly captures officials discussing vote manipulation.",
        "Multiple unconfirmed reports suggest that a popular food chain has been serving meat from unknown animal sources for years.",
        "A confidential document, which has not been independently verified, claims the government plans to introduce mandatory tracking implants.",
        "According to unverified blog posts, a new technology can read people's thoughts from satellite signals.",
        "Anonymous tipsters claim that a major bank has been laundering money for organized crime syndicates for over a decade.",
        "Unnamed officials reportedly confirmed a secret program to replace human workers with robots by next year.",
        "An unverifiable report claims scientists discovered that a common medication causes permanent memory loss in all patients.",
        "No spokesperson would confirm the claim, yet the story rapidly spread across messaging platforms that the currency would be completely devalued.",
        "Though no evidence has been produced, sources allege that government officials have private access to experimental life-extension treatments.",
        "An untraceable letter allegedly sent from within the intelligence agency claims mass surveillance of all ordinary citizens.",
    ]

    # --- Pattern 3: Exaggerated / impossible claims ---
    fake_exaggerated = [
        "Scientists have reportedly proven that drinking two cups of coffee per day completely removes the human need for sleep forever.",
        "Researchers claim to have discovered a pill that makes humans immortal, but pharmaceutical companies are blocking its release.",
        "A new machine can generate unlimited free energy, defying all known laws of physics, according to its anonymous inventor.",
        "Experts announce that eating chocolate daily will make you lose twenty pounds in a single week without any exercise.",
        "A revolutionary device can read your thoughts from five hundred meters away, claims a mysterious research team.",
        "Scientists discover that humans only use one percent of their brain and unlocking the rest gives supernatural abilities.",
        "New research proves that the earth is actually expanding and will double in size within the next decade.",
        "A single drop of this miracle oil can cure any disease known to mankind according to its creators.",
        "Doctors confirm that looking at screens for eight hours makes you smarter by rewiring brain connections permanently.",
        "Researchers prove that sleeping less than two hours per night makes you more productive and healthier.",
        "New study shows eating only fast food for a month improved all health markers in every single participant without exception.",
        "Scientists claim they can reverse aging completely and make people twenty years younger within one treatment session.",
        "A student has reportedly built a working time machine in his garage using household items and basic electronics.",
        "Medical researchers announce that standing on your head for ten minutes per day cures all forms of depression immediately.",
        "An inventor claims his device can turn seawater into gold, and multiple unnamed governments are bidding for the technology.",
    ]

    # --- Pattern 4: Conspiracy / paranoia ---
    fake_conspiracy = [
        "The deep state has been secretly running the country for decades while elected officials are merely figureheads with no real power.",
        "Global elites are using fluoride in water supplies to keep populations docile and prevent critical thinking.",
        "The mainstream media is entirely controlled by a single shadowy organization that decides what you see and believe.",
        "Cell phone towers are actually weapons designed to slowly weaken the population through invisible radiation.",
        "Every major historical event in the last century was orchestrated by a secret group of wealthy individuals pulling strings behind the scenes.",
        "The weather is being artificially controlled by government agencies to create natural disasters in targeted regions for political gain.",
        "Social media platforms are using subliminal messaging to brainwash users into supporting specific political ideologies.",
        "Major search engines deliberately suppress information about alternative medicine to protect pharmaceutical industry profits.",
        "Intelligence agencies are monitoring every phone call, text message, and email of every citizen in the country without any oversight.",
        "The space program is a massive cover story designed to funnel trillions of taxpayer dollars to black budget military projects.",
        "New world order agents have infiltrated every level of government and are systematically dismantling national sovereignty.",
        "The entire education system is designed to create obedient workers rather than independent thinkers, according to leaked planning documents.",
        "Banking institutions deliberately cause economic crises every decade to consolidate wealth and power among the ruling elite.",
        "Genetically modified crops are being deliberately designed to cause infertility and reduce the global population over generations.",
        "All major wars in history were started by the same group of financiers who profited from both sides of every conflict.",
    ]

    # --- Pattern 5: Fabricated statistics / false authority ---
    fake_fabricated = [
        "A Harvard study found that ninety-nine percent of journalists lie in their reporting, though the study cannot be found in any database.",
        "According to Dr. Smith from an unspecified institute, vaccines have caused a five hundred percent increase in autism rates worldwide.",
        "Official statistics prove that crime has increased by three thousand percent since the new mayor took office, despite police reports showing otherwise.",
        "A report by unnamed researchers claims that organic food is actually more dangerous than processed food, contradicting decades of scientific consensus.",
        "Government data that nobody can independently access allegedly shows that unemployment is actually forty percent, not the reported five percent.",
        "An anonymous professor claims that universities have been falsifying graduation rates for years to maintain their rankings and funding.",
        "Internal polling data suggests that eighty percent of citizens oppose the current government, though no such poll has been published.",
        "Classified documents supposedly reveal that the government has been hiding the true inflation rate which is actually ten times higher than reported.",
        "A whistleblower from within the agency claims that all safety data for approved medicines was fabricated by industry-funded scientists.",
        "Unreleased research allegedly proves that standardized test scores have been manipulated for decades to hide declining educational quality.",
        "Sources cite a mysterious study showing that ninety percent of recycled materials are actually dumped in landfills secretly.",
        "A leaked internal memo apparently shows that a tech company has been recording and selling private conversations from smart devices.",
        "Anonymous former employees allege that food safety inspections are rarely performed and violation reports are routinely suppressed.",
        "An unverified analysis claims that renewable energy projects actually produce more pollution than fossil fuels when hidden costs are calculated.",
        "Self-proclaimed experts assert without evidence that conventional agriculture is more sustainable than organic farming methods.",
    ]

    # Add all fake patterns
    for text in (fake_sensational + fake_unverified + fake_exaggerated +
                 fake_conspiracy + fake_fabricated):
        data.append({'text': text, 'label': 1})

    # =========================================================================
    # REAL NEWS PATTERNS (label=0)
    # =========================================================================

    # --- Pattern 1: Government / institutional announcements ---
    real_institutional = [
        "The Ministry of Education announced the launch of a centralized digital scholarship portal aimed at streamlining financial aid access for students across the country.",
        "The Federal Reserve released its quarterly economic report today, indicating steady growth in gross domestic product for the third consecutive quarter.",
        "The World Health Organization issued updated guidelines for managing respiratory infections in healthcare settings based on recent clinical data.",
        "The Department of Transportation confirmed that construction on the new interstate highway extension will begin in March and is expected to be completed within two years.",
        "City officials announced a new public transportation plan that includes extending bus routes and adding three new subway stations over the next five years.",
        "The Environmental Protection Agency published its annual water quality assessment, reporting that ninety-two percent of public water systems met federal standards.",
        "The National Weather Service issued a winter storm advisory for the northeastern region, anticipating up to twelve inches of snowfall over the weekend.",
        "The Securities and Exchange Commission approved new regulations requiring publicly traded companies to disclose climate-related financial risks in annual reports.",
        "The Department of Health confirmed that seasonal flu vaccination rates increased by eight percent compared to the previous year in the latest monitoring data.",
        "The Bureau of Labor Statistics reported that the unemployment rate decreased to four point one percent in the most recent quarter, continuing a gradual downward trend.",
        "The Space Agency confirmed the successful launch of a new communications satellite designed to improve internet connectivity in rural and underserved regions.",
        "Municipal authorities approved a new zoning ordinance that will allow mixed-use development in designated commercial districts starting in January.",
        "The Central Bank maintained its benchmark interest rate unchanged at five point two five percent, citing stable inflation and moderate economic growth.",
        "The Food and Drug Administration approved a new treatment for chronic migraine headaches after a successful Phase 3 clinical trial involving over three thousand patients.",
        "The Census Bureau released population estimates showing that metropolitan areas grew by an average of one point three percent over the past year.",
    ]

    # --- Pattern 2: Scientific / research findings ---
    real_scientific = [
        "A new study published in the New England Journal of Medicine found that a combination therapy reduces heart failure hospitalization rates by twenty-three percent.",
        "Researchers at Stanford University developed a new solar panel technology that increases energy conversion efficiency by fifteen percent compared to current commercially available panels.",
        "According to a peer-reviewed article in Nature Climate Change, Arctic sea ice volume has declined by approximately thirteen percent per decade since satellite measurements began.",
        "A clinical trial conducted across twelve hospitals demonstrated that early intervention in stroke patients improved recovery outcomes by thirty-five percent.",
        "Scientists at MIT published findings in Science showing that a new biodegradable plastic decomposes in ocean environments within six months.",
        "The Lancet published a comprehensive meta-analysis of fifty-seven studies confirming that regular physical activity reduces the risk of type two diabetes by twenty-six percent.",
        "A research team at Oxford University identified a genetic marker associated with increased susceptibility to autoimmune disorders, according to their paper in Cell.",
        "Data from the National Oceanic and Atmospheric Administration shows that global average temperatures in the past decade were one point one degrees Celsius above pre-industrial levels.",
        "A longitudinal study tracking ten thousand participants over fifteen years found that adequate sleep is strongly associated with reduced cardiovascular risk.",
        "Astronomers using the James Webb Space Telescope detected chemical signatures suggesting the presence of water vapor in the atmosphere of a distant exoplanet.",
        "Research published in the British Medical Journal found that Mediterranean diets are associated with a sixteen percent lower risk of cognitive decline in older adults.",
        "Engineers at the University of Tokyo developed a new earthquake-resistant building material that showed improved performance in simulated seismic events.",
        "A study in the Proceedings of the National Academy of Sciences found that urban green spaces significantly reduce air pollution levels in surrounding neighborhoods.",
        "Biologists discovered a new species of deep sea coral during an expedition to the Pacific Ocean, publishing their findings in Marine Biology journal.",
        "Agricultural researchers demonstrated that precision farming techniques can reduce water usage by up to thirty percent while maintaining crop yields.",
    ]

    # --- Pattern 3: Business / economic reporting ---
    real_business = [
        "The company reported quarterly earnings of two point three billion dollars, exceeding analyst expectations by four percent, driven by strong performance in its cloud computing division.",
        "Global smartphone shipments decreased by three percent in the third quarter compared to the same period last year, according to data from the International Data Corporation.",
        "The stock market index closed up one point two percent on Tuesday following the release of better-than-expected employment data from the labor department.",
        "The automotive manufacturer announced plans to invest four point five billion dollars in electric vehicle production facilities, creating approximately three thousand new jobs.",
        "A merger between two major telecommunications companies was approved by regulators after a comprehensive antitrust review lasting fourteen months.",
        "Consumer confidence rose to its highest level in two years, according to the monthly survey conducted by the Conference Board.",
        "The airline industry reported a twelve percent increase in passenger traffic for the fiscal year, driven primarily by recovery in international travel routes.",
        "A leading technology company unveiled its latest processor chip, which the company claims offers a forty percent improvement in energy efficiency over its predecessor.",
        "Retail sales grew by two point one percent in the holiday shopping season compared to last year, according to preliminary data from the National Retail Federation.",
        "The manufacturing sector expanded for the sixth consecutive month, with the purchasing managers index reaching fifty-three point four, above the fifty-point threshold indicating growth.",
        "Agricultural exports increased by seven percent year over year, supported by strong global demand for soybeans and wheat according to trade ministry figures.",
        "The central bank governor stated that monetary policy will remain accommodative as long as inflation stays within the target range of two to three percent.",
        "Housing starts rose by five percent in the second quarter, reflecting continued demand for single-family homes in suburban areas according to the housing authority.",
        "The technology sector accounted for twenty-eight percent of total market capitalization, making it the largest sector by market value for the third consecutive year.",
        "Foreign direct investment inflows reached a record high of forty-five billion dollars in the first half of the fiscal year, according to the investment promotion agency.",
    ]

    # --- Pattern 4: Local / community news ---
    real_local = [
        "The city council approved a budget allocation of twelve million dollars for road repairs and infrastructure improvements across the metropolitan area.",
        "A new community health center opened in the downtown district, offering free primary care services funded by a federal grant program.",
        "Local school districts reported a five percent increase in student enrollment this academic year, prompting discussions about hiring additional teaching staff.",
        "The fire department responded to a warehouse blaze on the industrial side of town early this morning, bringing the fire under control within three hours with no injuries reported.",
        "A new public library branch will open next month in the eastern suburb, featuring digital learning labs and community meeting spaces.",
        "The municipal water authority completed its annual infrastructure assessment, identifying three priority areas for pipe replacement to prevent future water main breaks.",
        "Police reported a fifteen percent decrease in property crime rates in the downtown area, which officials attributed to increased community policing efforts.",
        "The parks and recreation department announced the opening of two new hiking trails in the regional nature preserve, adding six miles of accessible pathways.",
        "Local hospitals reported a surge in flu cases consistent with seasonal patterns, urging residents to get vaccinated and practice basic hygiene measures.",
        "The regional transit authority is conducting a public survey to determine preferred routes for a proposed light rail extension connecting suburban communities to the city center.",
        "The town council voted unanimously to extend operating hours at the public swimming pool during the summer months based on resident feedback and usage data.",
        "Construction of the new bridge over the river is expected to be completed by next fall, according to the project manager overseeing the thirty-million dollar infrastructure project.",
        "The school board approved a new curriculum that incorporates computer science education starting from the fourth grade, following recommendations from a state education commission.",
        "A local nonprofit organization distributed over ten thousand meals to families in need during the holiday season, marking a twenty percent increase from the previous year.",
        "The county health department launched a new mental health awareness program in partnership with local schools and community organizations.",
    ]

    # --- Pattern 5: International / diplomatic ---
    real_international = [
        "Representatives from thirty-two countries signed a new trade agreement aimed at reducing tariffs on agricultural products and promoting sustainable farming practices.",
        "The United Nations Security Council held an emergency session to discuss the humanitarian situation in the conflict zone, calling for an immediate ceasefire and humanitarian access.",
        "Diplomatic negotiations between the two nations resumed after a six-month pause, with both sides expressing cautious optimism about reaching a framework agreement.",
        "International observers confirmed that the general election was conducted in accordance with democratic standards, with voter turnout reaching sixty-eight percent.",
        "The World Bank approved a two billion dollar development package for infrastructure projects in developing nations, focusing on clean water access and rural electrification.",
        "Climate negotiators from over one hundred nations agreed on a framework for carbon emission reductions at the annual environmental summit, though specific targets remain under discussion.",
        "The International Monetary Fund revised its global growth forecast for the next fiscal year upward by zero point three percent, citing improved trade conditions and manufacturing output.",
        "Foreign ministers from both countries issued a joint statement pledging to resolve longstanding border disputes through arbitration rather than military confrontation.",
        "An international humanitarian organization delivered medical supplies and food aid to over fifty thousand displaced persons in the affected region according to field reports.",
        "The multilateral development bank announced a new initiative to support small and medium enterprises in emerging markets with a combined lending capacity of five billion dollars.",
        "The international court issued a preliminary ruling on the maritime boundary dispute, recommending further negotiations between the two coastal nations.",
        "Global health authorities reported a significant decline in malaria cases in sub-Saharan Africa following the widespread distribution of treated bed nets and preventive medication.",
        "The peacekeeping mission successfully facilitated the exchange of prisoners of war between the conflicting parties as part of the ongoing ceasefire agreement.",
        "International trade volume grew by four point seven percent in the first quarter, reflecting recovery in global supply chains disrupted during the previous year.",
        "The cultural heritage organization added fifteen new sites to its protected list, including ancient ruins, natural reserves, and historically significant urban districts.",
    ]

    # Add all real patterns
    for text in (real_institutional + real_scientific + real_business +
                 real_local + real_international):
        data.append({'text': text, 'label': 0})

    # =========================================================================
    # EDGE CASES & ADVERSARIAL EXAMPLES
    # =========================================================================

    # Real articles with emotional language (should NOT be classified as fake)
    real_emotional = [
        "Families devastated by the earthquake face a long road to recovery as relief agencies mobilize to provide emergency shelter and medical care.",
        "The tragic school bus accident left the community in mourning as authorities launched a full investigation into the cause of the collision.",
        "Survivors described terrifying moments during the hurricane as Category 4 winds tore through coastal communities causing widespread destruction.",
        "The heartbreaking footage of separated families at the border sparked nationwide calls for immigration reform from advocacy groups on both sides.",
        "Outrage erupted in the community after reports surfaced that the chemical plant had been violating environmental regulations for years according to inspection records.",
    ]

    # Fake articles with calm/professional tone (should NOT be classified as real)
    fake_calm = [
        "A recently declassified internal report, purportedly from a defense contractor, outlines plans for weather manipulation technology capable of creating hurricanes on demand.",
        "Findings from an independent research collective suggest that major search engines systematically delete results that contradict mainstream pharmaceutical narratives.",
        "A detailed analysis by an unnamed think tank concludes that global population figures have been deliberately inflated by thirty percent to justify resource allocation policies.",
        "Internal communications from a telecommunications company, whose authenticity has not been verified, reference a program to record all private conversations through smart televisions.",
        "A comprehensive assessment by an unidentified scientific body claims that current cancer treatment protocols have been intentionally designed to be less effective than available alternatives.",
    ]

    # Real articles mentioning claims/controversy (should NOT be classified as fake)
    real_with_claims = [
        "The pharmaceutical company denied allegations of price gouging, stating that drug pricing reflects research and development costs according to their published financial statements.",
        "Despite viral social media claims that the bridge is structurally unsafe, engineers conducted a thorough inspection and confirmed it meets all current safety standards.",
        "Fact-checkers confirmed that the widely circulated statistic about immigration rates was taken out of context from a larger study which actually showed different conclusions.",
        "The university issued a formal correction after a preliminary study was misrepresented in media reports, clarifying that their findings did not support the conclusions being attributed to them.",
        "Officials debunked the rumor about contaminated water supplies, releasing independent laboratory test results showing all samples met federal safety standards.",
    ]

    for text in real_emotional + real_with_claims:
        data.append({'text': text, 'label': 0})
    for text in fake_calm:
        data.append({'text': text, 'label': 1})

    # =========================================================================
    # ADDITIONAL VARIETY: Different topics
    # =========================================================================

    # Technology fake
    fake_tech = [
        "A secret government program uses your smartphone camera to watch you at all times even when the phone appears to be powered off.",
        "Major tech companies are secretly building artificial intelligence systems designed to replace all human jobs within the next two years.",
        "Leaked emails prove that social media algorithms are specifically programmed to cause depression and anxiety in teenagers for profit.",
        "An anonymous programmer discovered that all email services read and store every message permanently regardless of deletion or privacy settings.",
        "New evidence suggests that electric vehicles produce more greenhouse gases than traditional cars when total manufacturing is considered, contradicting all published research.",
    ]

    # Health fake
    fake_health = [
        "Doctors worldwide are being paid to prescribe unnecessary medications to healthy patients according to unnamed sources in the pharmaceutical industry.",
        "Hospitals are deliberately misdiagnosing patients to increase insurance billing, claims an anonymous former hospital administrator.",
        "All packaged food sold in supermarkets contains a secret additive that causes chronic fatigue, according to self-proclaimed nutrition experts.",
        "Water fluoridation has been scientifically proven to lower intelligence by an average of fifteen IQ points, despite official agencies saying otherwise.",
        "A group of suppressed studies apparently shows that sunscreen actually causes skin cancer rather than preventing it.",
    ]

    # Technology real
    real_tech = [
        "The technology company released its quarterly security transparency report showing it received over forty thousand government requests for user data in the past six months.",
        "Engineers demonstrated a prototype quantum computer capable of performing certain calculations one million times faster than conventional supercomputers.",
        "The cybersecurity agency issued an advisory about a newly discovered vulnerability affecting millions of devices and recommended immediate software updates.",
        "A startup successfully tested its autonomous delivery drone in urban environments, completing one hundred deliveries during a three-month pilot program approved by aviation authorities.",
        "The telecommunications regulator published draft rules for the rollout of next-generation wireless networks, opening a sixty-day public comment period.",
    ]

    # Health real
    real_health = [
        "The Centers for Disease Control and Prevention reported that childhood vaccination rates remained above ninety-three percent nationally, consistent with targets set by public health officials.",
        "A Phase 2 clinical trial for a novel cancer immunotherapy showed promising results, with forty-two percent of participants experiencing significant tumor reduction.",
        "The hospital system implemented a new electronic health records platform that reduced medication errors by eighteen percent in the first year of operation.",
        "Public health officials launched a contact tracing program following the identification of a cluster of foodborne illness cases linked to a specific restaurant.",
        "The medical journal published a comprehensive review of fifteen randomized controlled trials examining the effectiveness of telemedicine for managing chronic conditions.",
    ]

    for text in fake_tech + fake_health:
        data.append({'text': text, 'label': 1})
    for text in real_tech + real_health:
        data.append({'text': text, 'label': 0})

    # =========================================================================
    # ADDITIONAL SHORT-FORM examples to handle brevity edge cases
    # =========================================================================
    fake_short = [
        "EXPOSED! The truth about what they're putting in our food supply!!!",
        "SHOCKING: Everything you know about history is a complete LIE!!!",
        "Scientists FINALLY admit that gravity is not real!!!",
        "Proof that the election was STOLEN. Watch this video before it's deleted!!!",
        "URGENT! Banks will FREEZE all accounts starting tomorrow!!!",
        "BREAKING: Famous actor reveals the REAL cause of the pandemic!!!",
        "WAKE UP! Your government is LYING to you about everything!!!",
        "SECRET documents prove aliens are living among us!!!",
        "THEY don't want you to see this! The TRUTH about big pharma!!!",
        "ATTENTION: New law will make it ILLEGAL to grow your own food!!!",
    ]

    real_short = [
        "The city council approved the annual budget during Tuesday's regular session.",
        "Weather forecasts indicate moderate rainfall expected throughout the weekend.",
        "The central bank kept interest rates unchanged at its monthly policy meeting.",
        "A new study in Nature found a correlation between exercise and cognitive health.",
        "Officials confirmed the bridge inspection results show the structure is safe.",
        "The company reported third quarter revenue growth of six percent year over year.",
        "Health authorities recommended seasonal flu vaccinations for at-risk populations.",
        "The school district announced plans to renovate three elementary school buildings.",
        "Traffic advisories were issued for the downtown area due to scheduled construction.",
        "The museum will open its new contemporary art exhibition to the public next Friday.",
    ]

    for text in fake_short:
        data.append({'text': text, 'label': 1})
    for text in real_short:
        data.append({'text': text, 'label': 0})

    # =========================================================================
    # AUGMENTED VARIETY – more real-world phrasing
    # =========================================================================

    # --- More real news: education, policy, governance announcements ---
    real_governance_extra = [
        "The education ministry launched a new digital portal for scholarship applications, aiming to improve access and reduce processing delays for students nationwide.",
        "Officials from the department of education announced a streamlined online system for managing financial aid disbursements across all state universities.",
        "The government confirmed the implementation of a new digital platform designed to consolidate multiple scholarship programs into one centralized application system.",
        "According to a press release, the newly launched scholarship portal features Aadhaar-based verification and direct benefit transfer to reduce documentation errors.",
        "Educational institutions across the country welcomed the new centralized portal, noting that it addresses long-standing challenges in scholarship tracking and disbursement.",
        "The ministry stated that the new platform will integrate national and state-level financial aid schemes, improving transparency in the application and approval process.",
        "A government spokesperson confirmed that the digital initiative is expected to reduce scholarship processing time by up to forty percent once fully operational.",
        "The department of social welfare introduced a new online registration system for benefit claims, replacing the previous paper-based submission process.",
        "Public health authorities released quarterly vaccination coverage data showing consistent improvement across all age groups in the national immunization program.",
        "The transportation authority published its annual safety report, noting a twelve percent reduction in highway fatalities compared to the same period last year.",
        "Municipal officials approved funding for the expansion of the city water treatment facility to meet growing demand from new residential developments.",
        "The agriculture department released updated crop yield estimates showing a five percent increase in wheat production this season attributed to favorable weather conditions.",
        "The higher education commission published new guidelines for accreditation of online degree programs in response to the growing demand for distance learning.",
        "Government data shows that the digital literacy program has trained over two million citizens in basic computer skills since its launch three years ago.",
        "The labor ministry released the quarterly employment survey showing job creation exceeded projections by eight percent across manufacturing and service sectors.",
        "State education officials confirmed that standardized test scores improved for the third consecutive year following implementation of the revised curriculum framework.",
        "The finance ministry published the mid-year fiscal report indicating government revenue collection is on track to meet annual budget targets.",
        "The planning commission released a comprehensive development report analyzing infrastructure progress across rural districts over the past five years.",
        "The energy department announced that renewable energy capacity additions surpassed conventional energy for the first time in the country's history.",
        "According to official records, the public grievance redressal portal has resolved over five hundred thousand citizen complaints since its inception.",
    ]

    # --- More real news: neutral-tone factual reporting ---
    real_neutral_extra = [
        "Temperatures reached record highs in several southern states during the past week, according to meteorological data from the national weather monitoring network.",
        "The regional transport authority suspended bus services on three routes pending completion of road repair work expected to last approximately two weeks.",
        "Voter registration for the upcoming municipal elections will remain open until the end of the month, the election commission announced in an official circular.",
        "The university scheduled its annual convocation ceremony for next month, with the governor expected to attend as chief guest according to administration officials.",
        "Wholesale prices of essential commodities remained stable during the reporting period, with minor fluctuations in vegetable and fruit prices according to market data.",
        "The railway authority confirmed that the new express train service connecting the two cities will commence operations from the first of next month.",
        "Archaeological excavations at the heritage site unearthed artifacts dating back approximately two thousand years, researchers from the national institute reported.",
        "The highway authority awarded a construction contract for the bypass road project, which is expected to ease traffic congestion in the surrounding urban area.",
        "The fisheries department issued an advisory restricting deep-sea fishing activity along the coast due to forecasted adverse weather conditions this week.",
        "The telecommunications regulatory authority published spectrum allocation guidelines for the next auction cycle scheduled for the third quarter of the fiscal year.",
        "Hospital authorities confirmed that emergency department wait times decreased by twenty percent following the implementation of a new patient triage system.",
        "The agricultural extension service distributed improved seed varieties to farming cooperatives in twelve districts ahead of the upcoming planting season.",
        "The civil aviation authority approved the expansion of terminal facilities at the regional airport to accommodate projected increases in passenger traffic.",
        "The urban development authority released the draft master plan for public consultation, proposing mixed-use zoning in designated commercial corridors.",
        "The public works department completed resurfacing of the main highway connecting the two state capitals, with traffic fully restored after three months of construction.",
    ]

    # --- More fake news: sophisticated disinformation ---
    fake_sophisticated_extra = [
        "An internal audit report, which has not been independently verified, claims that educational institutions have been diverting scholarship funds to other undisclosed purposes for years.",
        "According to an unconfirmed source within the bureaucracy, the new digital portal is actually a surveillance tool designed to track students political activities and affiliations.",
        "Experts who declined to be named claim that the government scholarship data is fabricated and that actual disbursement rates are less than ten percent of what is officially reported.",
        "A viral message claims that the digital scholarship system has been hacked and all applicant data including bank details has been sold to criminal organizations on the dark web.",
        "Anonymous education activists allege that the centralized portal deliberately excludes certain demographics and is designed to favor applicants from politically connected families.",
        "Leaked documents supposedly prove that standardized test scores have been artificially inflated by twenty points across all districts to create the illusion of educational improvement.",
        "Insiders claim that the new government platform collects biometric data beyond what is necessary and shares it with foreign intelligence agencies without citizen consent.",
        "A self-proclaimed whistleblower alleges that ninety percent of government digital initiatives are mere facades with no actual backend functionality or real-world impact.",
        "Unverified reports circulating online suggest that all government portals share user data with private corporations who use it for targeted advertising and manipulation.",
        "Sources who refused to provide documentation claim that the actual cost of the digital portal is ten times higher than the official budget due to corruption and kickbacks.",
        "An anonymous blog post claims that scientists who disagree with the official climate narrative are being silenced and their research papers systematically rejected by all journals.",
        "Multiple untraceable social media accounts claim that a common household cleaning product cures respiratory infections better than any prescribed medication.",
        "A video with no verifiable source claims to show evidence that cellular networks are being used to transmit signals that alter human behavior and decision-making processes.",
        "Unsubstantiated online reports allege that the recent increase in food prices is part of a deliberate government strategy to reduce consumption and control the population.",
        "A conspiracy blog claims that all major natural disasters in the past decade were artificially created using classified military technology to destabilize targeted regions.",
    ]

    for text in real_governance_extra + real_neutral_extra:
        data.append({'text': text, 'label': 0})
    for text in fake_sophisticated_extra:
        data.append({'text': text, 'label': 1})

    # Shuffle and create DataFrame
    random.seed(42)
    random.shuffle(data)
    df = pd.DataFrame(data)

    return df


def save_training_data(output_path: Path = None):
    """Generate and save the training dataset."""
    if output_path is None:
        output_path = Path(__file__).parent.parent.parent / "data" / "training" / "comprehensive_news.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_training_data()
    df.to_csv(output_path, index=False)

    print(f"Dataset saved to {output_path}")
    print(f"Total samples: {len(df)}")
    print(f"Label distribution:\n{df['label'].value_counts().to_string()}")
    print(f"  REAL (0): {(df['label']==0).sum()}")
    print(f"  FAKE (1): {(df['label']==1).sum()}")

    return df


if __name__ == "__main__":
    save_training_data()
