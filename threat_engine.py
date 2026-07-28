"""
=========================================================
CyberShield AI
Threat Intelligence Engine
=========================================================
"""

from collections import Counter


class ThreatEngine:

    def __init__(self):

        self.threat_database = {

            "Normal": {
                "Severity": "Safe",
                "Risk Score": 0,
                "Description": "No malicious activity detected.",
                "Recommendation": "No action required."
            },

            "Analysis": {
                "Severity": "Low",
                "Risk Score": 20,
                "Description": "Suspicious probing activity.",
                "Recommendation": "Monitor source IP and investigate unusual behaviour."
            },

            "Backdoor": {
                "Severity": "Critical",
                "Risk Score": 95,
                "Description": "Backdoor detected. Attackers may gain remote access.",
                "Recommendation": "Disconnect affected host immediately and perform incident response."
            },

            "DoS": {
                "Severity": "High",
                "Risk Score": 85,
                "Description": "Denial of Service attack attempting to exhaust resources.",
                "Recommendation": "Enable rate limiting, firewall rules and traffic filtering."
            },

            "Exploits": {
                "Severity": "Critical",
                "Risk Score": 98,
                "Description": "Known vulnerability exploitation attempt detected.",
                "Recommendation": "Patch vulnerable systems immediately."
            },

            "Fuzzers": {
                "Severity": "Medium",
                "Risk Score": 55,
                "Description": "Random input testing detected.",
                "Recommendation": "Inspect application logs and validate input handling."
            },

            "Generic": {
                "Severity": "High",
                "Risk Score": 80,
                "Description": "Generic attack pattern identified.",
                "Recommendation": "Perform detailed traffic inspection."
            },

            "Reconnaissance": {
                "Severity": "Medium",
                "Risk Score": 45,
                "Description": "Network scanning and information gathering activity.",
                "Recommendation": "Block suspicious scanners and monitor firewall logs."
            },

            "Shellcode": {
                "Severity": "Critical",
                "Risk Score": 99,
                "Description": "Shellcode execution attempt detected.",
                "Recommendation": "Isolate the system immediately and perform malware analysis."
            },

            "Worms": {
                "Severity": "Critical",
                "Risk Score": 100,
                "Description": "Self-replicating malware detected.",
                "Recommendation": "Disconnect infected hosts and begin containment procedures."
            }

        }

    # -----------------------------------------------------
    # Get Single Threat Information
    # -----------------------------------------------------

    def get_attack_info(self, attack):

        return self.threat_database.get(

            attack,

            {

                "Severity": "Unknown",

                "Risk Score": 0,

                "Description": "Unknown attack.",

                "Recommendation": "Manual investigation required."

            }

        )

    # -----------------------------------------------------
    # Threat Summary
    # -----------------------------------------------------

    def summarize(self, attack_counts):

        report = []

        for attack, count in attack_counts.items():

            info = self.get_attack_info(attack)

            report.append({

                "Attack": attack,

                "Count": count,

                "Severity": info["Severity"],

                "Risk Score": info["Risk Score"],

                "Description": info["Description"],

                "Recommendation": info["Recommendation"]

            })

        return report

    # -----------------------------------------------------
    # Highest Threat
    # -----------------------------------------------------

    def highest_risk_attack(self, attack_counts):

        highest_attack = None

        highest_score = -1

        for attack in attack_counts:

            info = self.get_attack_info(attack)

            if info["Risk Score"] > highest_score:

                highest_score = info["Risk Score"]

                highest_attack = attack

        return highest_attack

    # -----------------------------------------------------
    # Overall Risk Level
    # -----------------------------------------------------

    def overall_risk(self, attack_counts):

        if not attack_counts:
            return "Safe"

        total_score = 0
        total_attacks = 0

        for attack, count in attack_counts.items():

            score = self.get_attack_info(
                attack
            )["Risk Score"]

            total_score += score * count
            total_attacks += count

        average = total_score / max(total_attacks, 1)

        if average < 20:
            return "Low"

        elif average < 50:
            return "Medium"

        elif average < 80:
            return "High"

        return "Critical"

    # -----------------------------------------------------
    # Dashboard Summary
    # -----------------------------------------------------

    def dashboard_summary(self, predictions):

        counts = Counter(predictions)

        highest = self.highest_risk_attack(counts)

        return {

            "Attack Counts": dict(counts),

            "Highest Threat": highest,

            "Overall Risk": self.overall_risk(counts)

        }


# ---------------------------------------------------------
# Testing
# ---------------------------------------------------------

if __name__ == "__main__":

    engine = ThreatEngine()

    attacks = {

        "Normal": 200,

        "Generic": 80,

        "Backdoor": 5,

        "Reconnaissance": 15,

        "Shellcode": 2

    }

    print("\nThreat Summary\n")

    for row in engine.summarize(attacks):

        print(row)

    print("\nDashboard Summary\n")

    print(engine.dashboard_summary([
        "Normal",
        "Normal",
        "Backdoor",
        "Generic",
        "Shellcode",
        "Generic"
    ]))