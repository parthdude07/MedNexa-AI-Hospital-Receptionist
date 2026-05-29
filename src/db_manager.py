import json
import os

class MockDB:
    def __init__(self, db_path):
        self.db_path = db_path
        if not os.path.exists(self.db_path):
            with open(self.db_path, 'w') as f:
                json.dump({"bookings": []}, f)
                
    def load(self):
        with open(self.db_path, 'r') as f:
            return json.load(f)
            
    def save(self, data):
        with open(self.db_path, 'w') as f:
            json.dump(data, f, indent=4)
            
    def book(self, doctor, time_slot):
        data = self.load()
        for b in data['bookings']:
            if b['doctor'].lower() in doctor.lower() and b['time'].lower() == time_slot.lower():
                return False # Already booked
                
        data['bookings'].append({"doctor": doctor, "time": time_slot})
        self.save(data)
        return True
        
    def cancel(self, doctor, time_slot):
        data = self.load()
        initial_len = len(data['bookings'])
        data['bookings'] = [b for b in data['bookings'] if not (b['doctor'].lower() in doctor.lower() and b['time'].lower() == time_slot.lower())]
        self.save(data)
        return len(data['bookings']) < initial_len
        
    def get_all_bookings(self):
        data = self.load()
        return data['bookings']
