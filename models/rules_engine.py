import re
from typing import Optional

class MTSEngine:
    """
    Rule-based engine to compute the Malaysian Triage Scale (MTS) level (1-5) 
    and output recommended healthcare allocations based on Vitals and Medical History.
    """
    
    # MTS Levels
    MTS_RESUSCITATION = 1
    MTS_EMERGENCY = 2
    MTS_URGENT = 3
    MTS_EARLY_CARE = 4
    MTS_ROUTINE = 5
    
    ZONE_NAMES = {
        1: "Resuscitation (Red Zone)",
        2: "Emergency (Red Zone)",
        3: "Urgent (Yellow Zone)",
        4: "Early Care (Green Zone)",
        5: "Routine (Green Zone)"
    }
    
    ALLOCATIONS = {
        1: "Hospital Emergency Department",
        2: "Hospital Emergency Department",
        3: "Hospital",
        4: "Clinic",
        5: "Clinic"
    }

    def __init__(self):
        pass

    def evaluate(self, vitals: dict, medical_history: dict, predicted_disease: Optional[str] = None, chief_complaint: str = "") -> dict:
        """
        Evaluates the MTS level based on strict rules for vitals (e.g. low SpO2, high HR)
        and escalates severity if specific chronic conditions or age risks are present in medical_history.
        """
        level = self.MTS_ROUTINE
        reason = []
        
        # Parse vitals
        spo2 = float(vitals.get('Oxygen Saturation (%)', 100)) if vitals.get('Oxygen Saturation (%)') else 100
        hr = float(vitals.get('Heart Rate (BPM)', 80)) if vitals.get('Heart Rate (BPM)') else 80
        rr = float(vitals.get('Respiratory Rate', 16)) if vitals.get('Respiratory Rate') else 16
        temp = float(vitals.get('Temperature (°C)', 37.0)) if vitals.get('Temperature (°C)') else 37.0
        loc = vitals.get('Level of Consciousness', 'Alert')
        
        bp_str = vitals.get('Blood Pressure (mmHg)', '120/80')
        sys_bp = 120
        if bp_str and '/' in bp_str:
            try:
                sys_bp = float(bp_str.split('/')[0])
            except:
                pass

        # Extract pain scale from chief complaint
        pain_match = re.search(r'(\d+)\s*(?:out of|/)\s*10', chief_complaint, re.IGNORECASE)
        pain_scale = 0
        if pain_match:
            try:
                pain_scale = int(pain_match.group(1))
            except ValueError:
                pass

        # 1. Evaluate Resuscitation / Emergency (Red Zone)
        if loc in ['Unresponsive', 'Pain (Responds to pain)']:
            level = min(level, self.MTS_RESUSCITATION)
            reason.append(f"Severely reduced level of consciousness ({loc}).")
            
        if spo2 < 90:
            level = min(level, self.MTS_EMERGENCY)
            reason.append(f"Critical oxygen saturation ({spo2}%).")
            
        if hr > 130 or hr < 40:
            level = min(level, self.MTS_EMERGENCY)
            reason.append(f"Abnormal heart rate ({hr} BPM).")
            
        if sys_bp < 90:
            level = min(level, self.MTS_EMERGENCY)
            reason.append(f"Hypotension detected (Systolic BP: {sys_bp}).")
            
        if pain_scale >= 9:
            level = min(level, self.MTS_EMERGENCY)
            reason.append(f"Severe pain reported ({pain_scale}/10).")

        # 2. Evaluate Urgent (Yellow Zone)
        if level > self.MTS_EMERGENCY:
            if 90 <= spo2 < 95:
                level = min(level, self.MTS_URGENT)
                reason.append(f"Low oxygen saturation ({spo2}%).")
            if 110 < hr <= 130 or 40 <= hr < 50:
                level = min(level, self.MTS_URGENT)
                reason.append(f"Elevated or depressed heart rate ({hr} BPM).")
            if temp > 39.0 or temp < 35.0:
                level = min(level, self.MTS_URGENT)
                reason.append(f"Abnormal temperature ({temp}°C).")
            if loc == 'Voice (Responds to voice)':
                level = min(level, self.MTS_URGENT)
                reason.append(f"Altered level of consciousness ({loc}).")
            if 7 <= pain_scale < 9:
                level = min(level, self.MTS_URGENT)
                reason.append(f"Significant pain reported ({pain_scale}/10).")

        # 3. Evaluate Early Care (Green Zone)
        if level > self.MTS_URGENT:
            if 38.0 <= temp <= 39.0:
                level = min(level, self.MTS_EARLY_CARE)
                reason.append(f"Fever detected ({temp}°C).")

        # Evaluate Medical History (Chronic Conditions & Age)
        chronic = medical_history.get('Chronic Conditions', [])
        age = medical_history.get('Age', 30)
        
        risk_factors = []
        if isinstance(chronic, list):
            for condition in chronic:
                if condition != 'None':
                    risk_factors.append(condition)
        
        try:
            age = int(age)
            if age > 65:
                risk_factors.append("Elderly (>65 yrs)")
        except:
            pass

        # Escalation rule
        if len(risk_factors) > 0 and level > self.MTS_URGENT:
            level = self.MTS_URGENT
            reason.append(f"Escalated due to high-risk medical history ({', '.join(risk_factors)}).")

        if level == self.MTS_ROUTINE and not reason:
            reason.append("Vitals are stable and no high-risk conditions reported.")
            
        final_reason = " ".join(reason)

        return {
            "mts_level": level,
            "mts_zone_name": self.ZONE_NAMES[level],
            "recommended_healthcare": self.ALLOCATIONS[level],
            "recommendation_reason": final_reason
        }
